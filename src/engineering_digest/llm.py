"""The one module that calls the Anthropic API: requests, the per-run budget, retries and usage."""

import hashlib
import html
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any, Literal

import httpx2
from anthropic import Anthropic, APIConnectionError, APIStatusError, transform_schema
from anthropic.types import Message
from pydantic import BaseModel, SecretStr, ValidationError

from engineering_digest.settings import LLMConfig, LLMStage

type Stage = Literal["sorting", "summaries"]
type JsonSchema = dict[str, Any]

# A request whose output is unusable is sent this many more times; a refusal is never resent.
RETRIES_FOR_UNUSABLE_OUTPUT = 1
# The budget's worst case for input: no prompt has fewer characters per token than this.
MIN_CHARACTERS_PER_TOKEN = 2


@dataclass(frozen=True)
class Task[M: BaseModel]:
    """One kind of request: its system prompt, and the output type and schema the answer must match."""

    system: str
    output_type: type[M]
    schema: JsonSchema

    @property
    def version(self) -> str:
        """12 hex digits that change whenever the system prompt or the schema does."""
        text = self.system + json.dumps(self.schema, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class StageUsage:
    """What one stage did in a run.

    `requests` counts every request sent, retries included. Of the questions asked, `answered`
    counts those that got usable output and `failed` those that didn't, refusals included.
    `cached` counts the articles answered from the database instead.
    """

    requests: int = 0
    answered: int = 0
    failed: int = 0
    cached: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0

    def __add__(self, other: StageUsage) -> StageUsage:
        return StageUsage(
            **{
                field.name: getattr(self, field.name) + getattr(other, field.name)
                for field in fields(self)
            }
        )


@dataclass(frozen=True)
class LLMReport:
    """The run's usage per stage, and why requests stopped being sent, if they did."""

    config: LLMConfig
    sorting: StageUsage
    summaries: StageUsage
    stop_reason: str | None

    @property
    def cost(self) -> float:
        return self.sorting.cost + self.summaries.cost

    @property
    def stop_note(self) -> str | None:
        """Why the LLM was skipped or stopped, and what that means for the digest; None if it wasn't."""
        if self.stop_reason is None:
            return None
        sent_any = self.sorting.requests or self.summaries.requests
        return (
            f"LLM {'stopped' if sent_any else 'skipped'}: {self.stop_reason}."
            " Articles without an assessment are ranked by keywords, and items without"
            " a summary show their feed text."
        )


def output_schema(output_type: type[BaseModel]) -> JsonSchema:
    """The JSON schema for `output_type` in the form the API accepts.

    The API can't enforce limits such as a string's maximum length, so this schema leaves them
    out and Pydantic checks them when the answer is validated. Output types set them a little
    above what their prompts ask for, so a slightly long field doesn't fail the request.
    """
    return transform_schema(output_type)


def article_block(number: int, text: str, **attributes: str) -> str:
    """An `<article n="…">` block holding `text` as data.

    The text and attributes are HTML-escaped, so nothing in them can end the block early.
    """
    attribute_text = "".join(
        f' {name}="{html.escape(value)}"' for name, value in attributes.items()
    )
    return f'<article n="{number}"{attribute_text}>\n{html.escape(text)}\n</article>'


def cost(stage: LLMStage, input_tokens: int, output_tokens: int) -> float:
    """The price in US dollars of the given tokens at `stage`'s rates."""
    return (
        input_tokens * stage.input_price + output_tokens * stage.output_price
    ) / 1_000_000


def dollars(amount: float) -> str:
    """`amount` as "$0.81", or with four decimals when it's under a cent, as "$0.0042"."""
    return f"${amount:.2f}" if amount >= 0.01 or amount == 0 else f"${amount:.4f}"


class LLM:
    """Sends a run's requests one at a time, within its budget, and keeps their usage per stage."""

    def __init__(
        self, config: LLMConfig, client: Anthropic | None, stop_reason: str | None
    ) -> None:
        self.config = config
        self._client = client
        self._stop_reason = stop_reason
        self._usage: dict[Stage, StageUsage] = {
            "sorting": StageUsage(),
            "summaries": StageUsage(),
        }

    def stage(self, stage: Stage) -> LLMStage:
        return self.config.sorting if stage == "sorting" else self.config.summaries

    def record_cached(self, stage: Stage, articles: int) -> None:
        self._usage[stage] += StageUsage(cached=articles)

    def report(self) -> LLMReport:
        return LLMReport(
            self.config,
            self._usage["sorting"],
            self._usage["summaries"],
            self._stop_reason,
        )

    def ask[M: BaseModel](
        self,
        stage: Stage,
        task: Task[M],
        prompt: str,
        is_complete: Callable[[M], bool] = lambda _output: True,
    ) -> M | None:
        """`task`'s answer to `prompt`, validated and passing `is_complete`.

        None if the request wasn't sent (no client, an earlier API error, or the budget), was
        refused, or gave unusable output on every attempt.
        """
        settings = self.stage(stage)
        characters = len(task.system) + len(prompt) + len(json.dumps(task.schema))
        sent = False
        for _attempt in range(1 + RETRIES_FOR_UNUSABLE_OUTPUT):
            client = self._client
            if client is None or self._stop_reason:
                break
            self._stop_reason = self._over_budget(stage, characters)
            if self._stop_reason:
                break
            try:
                message = client.messages.create(
                    model=settings.model,
                    max_tokens=settings.max_tokens,
                    system=task.system,
                    messages=[{"role": "user", "content": prompt}],
                    output_config={
                        "effort": settings.effort,
                        "format": {"type": "json_schema", "schema": task.schema},
                    },
                )
            except APIStatusError as error:
                # The SDK has already retried what retrying can help: rate limits, overload, 5xx.
                # Its message starts with the status code.
                self._usage[stage] += StageUsage(requests=1)
                self._stop_reason = f"the API answered {error.message}"
                break
            except APIConnectionError as error:
                self._stop_reason = f"the API couldn't be reached: {error}"
                break
            sent = True
            self._add_usage(stage, message)
            if message.stop_reason == "refusal":
                break
            output = _validated(message, task.output_type)
            if output is not None and is_complete(output):
                self._usage[stage] += StageUsage(answered=1)
                return output
        if sent:
            self._usage[stage] += StageUsage(failed=1)
        return None

    def _over_budget(self, stage: Stage, characters: int) -> str | None:
        """Why a request of `characters` can't be sent, if its worst case would pass the budget."""
        settings = self.stage(stage)
        worst_case = cost(
            settings,
            math.ceil(characters / MIN_CHARACTERS_PER_TOKEN),
            settings.max_tokens,
        )
        budget = self.config.max_cost_per_run
        if sum(usage.cost for usage in self._usage.values()) + worst_case <= budget:
            return None
        return (
            f"the next {stage} request could cost up to {dollars(worst_case)},"
            f" which would take this run past its {dollars(budget)} budget"
        )

    def _add_usage(self, stage: Stage, message: Message) -> None:
        tokens_in, tokens_out = message.usage.input_tokens, message.usage.output_tokens
        self._usage[stage] += StageUsage(
            requests=1,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost=cost(self.stage(stage), tokens_in, tokens_out),
        )


def connect(
    api_key: SecretStr | None,
    config: LLMConfig,
    http_client: httpx2.Client | None = None,
) -> LLM:
    """An LLM that sends with `api_key`, or with no key, one that sends nothing and says why."""
    if api_key is None:
        return offline(config, "there's no ANTHROPIC_API_KEY in .env")
    # Passing the key means the SDK never looks for another credential on this machine.
    client = Anthropic(api_key=api_key.get_secret_value(), http_client=http_client)
    return LLM(config, client, stop_reason=None)


def offline(config: LLMConfig, reason: str) -> LLM:
    """An LLM that sends nothing, because of `reason`."""
    return LLM(config, client=None, stop_reason=reason)


def _validated[M: BaseModel](message: Message, output_type: type[M]) -> M | None:
    """The answer in `message` as `output_type`; None unless it finished normally and validates."""
    if message.stop_reason != "end_turn":
        return None
    # The answer is in text blocks; thinking blocks come before it.
    text = "".join(block.text for block in message.content if block.type == "text")
    try:
        return output_type.model_validate_json(text)
    except ValidationError:
        return None
