"""A stand-in for the Anthropic Messages API, served to the SDK through httpx2's mock transport."""

import json
from collections.abc import Callable
from typing import Any, Literal

import httpx2
import pytest
from pydantic import BaseModel, SecretStr

from engineering_digest.assess import Rating, Ratings
from engineering_digest.llm import LLM, connect
from engineering_digest.settings import LLMConfig
from engineering_digest.summarize import SummaryOutput

type Body = dict[str, Any]
type Reply = httpx2.Response | Callable[[Body], httpx2.Response]


def message(
    text: str,
    stop_reason: str = "end_turn",
    input_tokens: int = 1000,
    output_tokens: int = 100,
) -> httpx2.Response:
    """A Messages API response whose answer is `text`, after an empty thinking block."""
    return httpx2.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "test"},
                {"type": "text", "text": text},
            ],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        },
    )


def answer(
    output: BaseModel, input_tokens: int = 1000, output_tokens: int = 100
) -> httpx2.Response:
    """A response whose answer is `output` as JSON."""
    return message(
        output.model_dump_json(),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def api_error(status: int, text: str) -> httpx2.Response:
    return httpx2.Response(
        status,
        json={"type": "error", "error": {"type": "api_error", "message": text}},
    )


def prompt_of(body: Body) -> str:
    """The user message of a request body."""
    content: str = body["messages"][0]["content"]
    return content


def articles_in(body: Body) -> int:
    """How many article blocks a request's user message holds."""
    return prompt_of(body).count('<article n="')


def rate_every_article(
    topic: str, relevance: Literal[1, 2, 3, 4, 5] = 5
) -> Callable[[Body], httpx2.Response]:
    """A reply to a sorting request that rates each of its articles with `topic` and `relevance`."""

    def reply(body: Body) -> httpx2.Response:
        ratings = [
            Rating(
                number=number,
                topic=topic,
                relevance=relevance,
                impact=3,
                reason="A test rating.",
            )
            for number in range(1, articles_in(body) + 1)
        ]
        return answer(Ratings(ratings=ratings))

    return reply


def summary(headline: str = "A summed-up headline", **fields: str) -> httpx2.Response:
    """A reply to a summary request; `fields` replaces any of the other made-up fields."""
    output = {
        "headline": headline,
        "what_happened": "Something happened.",
        "why_it_matters": "It matters.",
        "action": "try",
        "caveats": "",
    } | fields
    return answer(SummaryOutput.model_validate(output))


class FakeAPI:
    """Answers each request with the next reply, or with `default` once the replies run out."""

    def __init__(self, *replies: Reply, default: Reply | None = None) -> None:
        self.replies: list[Reply] = list(replies)
        self.default = default
        self.requests: list[Body] = []

    def http_client(self) -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(self._handle))

    def llm(self, config: LLMConfig) -> LLM:
        """An LLM with a key whose requests come here."""
        return connect(SecretStr("test-key"), config, self.http_client())

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        body: Body = json.loads(request.content)
        self.requests.append(body)
        if self.replies:
            reply = self.replies.pop(0)
        elif self.default is not None:
            reply = self.default
        else:
            pytest.fail(f"Unexpected request #{len(self.requests)} to the API")
        return reply(body) if callable(reply) else reply
