import re
import sqlite3
from datetime import timedelta

import httpx2
import pytest
from factories import NOW, WEEK_BEFORE_NOW, article, source
from fake_api import FakeAPI, message, prompt_of, rate_every_article, summary

from engineering_digest.digest import Digest, DigestItem
from engineering_digest.pipeline import build_digest
from engineering_digest.settings import Preferences, Settings, Source
from engineering_digest.storage import Summary, results_for, store_articles
from engineering_digest.summarize import (
    SOURCE_TEXT_LENGTH,
    SUMMARY_TASK,
    summary_prompt,
)


def digest_of(
    connection: sqlite3.Connection,
    preferences: Preferences,
    api: FakeAPI,
    sources: tuple[Source, ...] = (source(),),
) -> Digest:
    llm = api.llm(preferences.llm)
    return build_digest(
        connection, Settings(sources, preferences, None), llm, WEEK_BEFORE_NOW, NOW
    )


def test_a_valid_summary_is_stored_and_attached_to_its_item(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    store_articles(connection, [article("Notes")])
    api = FakeAPI(
        rate_every_article("tools"),
        summary("Notes, summed up", action="investigate", caveats="A vendor's claim."),
    )

    digest = digest_of(connection, preferences, api)

    expected = Summary(
        "Notes, summed up",
        "Something happened.",
        "It matters.",
        "investigate",
        "A vendor's claim.",
    )
    [item] = digest.items
    assert (item.summary, item.headline) == (expected, "Notes, summed up")
    assert results_for(
        connection, Summary, [item.newest.id], "summaries-model", SUMMARY_TASK.version
    ) == {item.newest.id: expected}
    assert api.requests[1]["model"] == "summaries-model"


@pytest.mark.parametrize(
    "unusable",
    [
        message("", stop_reason="refusal"),
        message('{"headline": "Cut', stop_reason="max_tokens"),
    ],
    ids=["refusal", "max_tokens"],
)
def test_an_item_without_a_usable_summary_keeps_its_title_and_snippet(
    connection: sqlite3.Connection,
    preferences: Preferences,
    unusable: httpx2.Response,
) -> None:
    store_articles(connection, [article("Notes", snippet="<p>The feed's text.</p>")])
    # A max_tokens answer is retried once; a refusal isn't, so its second reply goes unused.
    api = FakeAPI(rate_every_article("tools"), unusable, unusable)

    digest = digest_of(connection, preferences, api)

    [item] = digest.items
    assert (item.summary, item.headline, item.snippet) == (
        None,
        "Notes",
        "The feed's text.",
    )
    assert digest.llm.summaries.failed == 1


def test_a_rerun_sends_no_requests(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    store_articles(
        connection, [article("Notes"), article("More notes", age=timedelta(hours=2))]
    )
    first = digest_of(
        connection,
        preferences,
        FakeAPI(rate_every_article("tools"), summary("One"), summary("Two")),
    )
    rerun_api = FakeAPI()

    rerun = digest_of(connection, preferences, rerun_api)

    assert rerun_api.requests == []
    assert rerun.items == first.items
    assert (rerun.llm.sorting.cached, rerun.llm.summaries.cached) == (2, 2)
    assert rerun.llm.cost == 0


def test_a_rollup_request_holds_its_releases_newest_first_up_to_the_cap() -> None:
    # Each release has 9,000 characters of text, so the cap of 20,000 cuts the third one short
    # and leaves out the fourth.
    releases = tuple(
        article(
            f"v{number}",
            source_id="releases",
            age=timedelta(hours=10 - number),
            snippet="word " * 1800,
        )
        for number in (4, 3, 2, 1)
    )
    item = DigestItem("tools", source("releases", rollup=True), releases, 1.0)

    prompt = summary_prompt(item)

    assert prompt.startswith("Source: Releases\n\n")
    titles = re.findall(r'<article n="\d" title="(v\d)"', prompt)
    assert titles == ["v4", "v3", "v2"]
    text_length = sum(
        len(text)
        for text in re.findall(r"<article [^>]*>\n(.*?)\n</article>", prompt, re.DOTALL)
    )
    assert SOURCE_TEXT_LENGTH - 10 <= text_length <= SOURCE_TEXT_LENGTH
    assert prompt.count("…") == 1


def test_a_budget_that_runs_out_summarizes_the_best_items_first(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    # Sorting fits, and so does one summary's worst case (about $0.20 of output at most), but a
    # second one's would pass $0.215.
    tight = preferences.model_copy(
        update={"llm": preferences.llm.model_copy(update={"max_cost_per_run": 0.215})}
    )
    store_articles(
        connection,
        [
            article("Fair notes", source_id="fair"),
            article("Best notes", source_id="best", age=timedelta(hours=2)),
        ],
    )
    api = FakeAPI(rate_every_article("tools"), summary("The best, summed up"))

    digest = digest_of(
        connection,
        tight,
        api,
        sources=(source("best", credibility=5), source("fair", credibility=4)),
    )

    assert [item.headline for item in digest.items] == [
        "The best, summed up",
        "Fair notes",
    ]
    assert "Best notes" in prompt_of(api.requests[1])
    assert digest.llm.stop_reason is not None
    assert digest.llm.stop_reason.startswith("the next summaries request")
    assert digest.llm.cost <= 0.215
