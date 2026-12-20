from pathlib import Path

import httpx2
import pytest
from fake_api import FakeAPI, answer, api_error, message
from pydantic import BaseModel

from engineering_digest import llm as llm_module
from engineering_digest.llm import Task, connect, cost, dollars, output_schema
from engineering_digest.settings import Preferences, load_settings


class Answer(BaseModel):
    words: list[str]


TASK = Task("Answer with words.", Answer, output_schema(Answer))
VALID = Answer(words=["one", "two"])


def test_with_an_empty_key_no_client_is_built_even_with_another_credential_set(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / ".env").write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "a-token-the-sdk-would-find")

    def refuse(**_options: object) -> None:
        pytest.fail("A client was built without an API key")

    monkeypatch.setattr(llm_module, "Anthropic", refuse)
    settings = load_settings(root)

    llm = connect(settings.anthropic_api_key, settings.preferences.llm)

    assert llm.ask("sorting", TASK, "Hello") is None
    assert llm.report().stop_reason == "there's no ANTHROPIC_API_KEY in .env"


@pytest.mark.parametrize(
    ("stage", "model", "effort", "max_tokens"),
    [
        ("sorting", "sorting-model", "low", 1000),
        ("summaries", "summaries-model", "medium", 2000),
    ],
)
def test_each_stage_sends_its_configured_model_effort_and_max_tokens(
    preferences: Preferences,
    stage: llm_module.Stage,
    model: str,
    effort: str,
    max_tokens: int,
) -> None:
    api = FakeAPI(answer(VALID))
    llm = api.llm(preferences.llm)

    assert llm.ask(stage, TASK, "Hello") == VALID

    [body] = api.requests
    assert (body["model"], body["max_tokens"]) == (model, max_tokens)
    assert body["output_config"] == {
        "effort": effort,
        "format": {"type": "json_schema", "schema": TASK.schema},
    }
    assert body["system"] == TASK.system
    assert body["messages"] == [{"role": "user", "content": "Hello"}]
    assert "temperature" not in body and "thinking" not in body


def test_the_cost_of_known_token_counts_matches_the_configured_prices(
    preferences: Preferences,
) -> None:
    api = FakeAPI(
        answer(VALID, input_tokens=200_000, output_tokens=30_000),
        answer(VALID, input_tokens=10_000, output_tokens=1_000),
    )
    llm = api.llm(preferences.llm)

    llm.ask("sorting", TASK, "Hello")
    llm.ask("summaries", TASK, "Hello")

    report = llm.report()
    # Sorting: 0.2M in at $1 and 0.03M out at $10. Summaries: 0.01M in at $10 and 0.001M out at $100.
    assert report.sorting.cost == pytest.approx(0.2 + 0.3)
    assert report.summaries.cost == pytest.approx(0.1 + 0.1)
    assert report.cost == pytest.approx(0.7)
    assert (report.sorting.input_tokens, report.sorting.output_tokens) == (
        200_000,
        30_000,
    )
    assert cost(preferences.llm.summaries, 1_000_000, 0) == 10.0


def test_a_budget_smaller_than_one_request_sends_nothing_and_says_why(
    preferences: Preferences,
) -> None:
    # The worst case is at least max_tokens (1,000) of output at $10 per million: $0.01.
    config = preferences.llm.model_copy(update={"max_cost_per_run": 0.005})
    api = FakeAPI()
    llm = api.llm(config)

    assert llm.ask("sorting", TASK, "Hello") is None

    assert api.requests == []
    stop_reason = llm.report().stop_reason
    assert stop_reason is not None
    assert stop_reason.startswith("the next sorting request could cost up to $0.01")
    assert stop_reason.endswith("past its $0.0050 budget")


def test_spending_stops_before_a_request_that_could_pass_the_budget(
    preferences: Preferences,
) -> None:
    # The first request costs $0.50; the second one's worst case (over $0.01) would pass $0.505.
    config = preferences.llm.model_copy(update={"max_cost_per_run": 0.505})
    api = FakeAPI(answer(VALID, input_tokens=500_000, output_tokens=0))
    llm = api.llm(config)

    assert llm.ask("sorting", TASK, "Hello") == VALID
    assert llm.ask("sorting", TASK, "Hello") is None

    assert len(api.requests) == 1
    assert llm.report().cost <= 0.505


@pytest.mark.parametrize(
    "unusable",
    [
        message(VALID.model_dump_json()[:10], stop_reason="max_tokens"),
        message("not JSON"),
        message('{"words": "not a list"}'),
    ],
    ids=["max_tokens", "invalid JSON", "wrong shape"],
)
def test_unusable_output_is_retried_once_then_fails(
    preferences: Preferences, unusable: httpx2.Response
) -> None:
    api = FakeAPI(unusable, unusable)
    llm = api.llm(preferences.llm)

    assert llm.ask("sorting", TASK, "Hello") is None

    assert len(api.requests) == 2
    report = llm.report()
    assert (report.sorting.requests, report.sorting.failed) == (2, 1)
    assert report.stop_reason is None


def test_a_retry_that_succeeds_returns_its_output(preferences: Preferences) -> None:
    api = FakeAPI(message("not JSON"), answer(VALID))
    llm = api.llm(preferences.llm)

    assert llm.ask("sorting", TASK, "Hello") == VALID
    assert llm.report().sorting.failed == 0


def test_output_that_fails_the_completeness_check_is_retried(
    preferences: Preferences,
) -> None:
    api = FakeAPI(answer(Answer(words=["one"])), answer(VALID))
    llm = api.llm(preferences.llm)

    output = llm.ask("sorting", TASK, "Hello", lambda answer: len(answer.words) == 2)

    assert output == VALID
    assert len(api.requests) == 2


def test_a_refusal_is_not_retried(preferences: Preferences) -> None:
    api = FakeAPI(message("", stop_reason="refusal"), answer(VALID))
    llm = api.llm(preferences.llm)

    assert llm.ask("summaries", TASK, "Hello") is None

    assert len(api.requests) == 1
    assert llm.report().summaries.failed == 1
    # A refusal concerns one request, so later requests are still sent.
    assert llm.ask("summaries", TASK, "Hello") == VALID


def test_an_api_error_stops_later_requests(preferences: Preferences) -> None:
    api = FakeAPI(api_error(401, "invalid x-api-key"))
    llm = api.llm(preferences.llm)

    assert llm.ask("sorting", TASK, "Hello") is None
    assert llm.ask("summaries", TASK, "Hello") is None

    assert len(api.requests) == 1
    stop_reason = llm.report().stop_reason
    assert stop_reason is not None and stop_reason.startswith("the API answered 401")


def test_a_task_version_changes_with_its_prompt_or_schema() -> None:
    class Other(BaseModel):
        words: list[str]
        count: int

    versions = {
        TASK.version,
        Task("Answer with other words.", Answer, TASK.schema).version,
        Task(TASK.system, Other, output_schema(Other)).version,
    }

    assert len(versions) == 3
    assert TASK.version == Task(TASK.system, Answer, output_schema(Answer)).version
    assert len(TASK.version) == 12


@pytest.mark.parametrize(
    ("amount", "expected"), [(0.8123, "$0.81"), (0.0042, "$0.0042"), (0, "$0.00")]
)
def test_dollars(amount: float, expected: str) -> None:
    assert dollars(amount) == expected
