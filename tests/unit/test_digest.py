import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import pytest
from pydantic import HttpUrl

from engineering_digest.digest import (
    Digest,
    build_digest,
    plain_text,
    render_html,
    write_digest,
)
from engineering_digest.settings import Preferences, Scoring, Settings, Source
from engineering_digest.storage import Article, store_articles

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)


def source(
    source_id: str = "blog",
    credibility: int = 5,
    rollup: bool = False,
    enabled: bool = True,
) -> Source:
    return Source(
        id=source_id,
        name=source_id.title(),
        url=HttpUrl(f"https://{source_id}.example.com/feed.xml"),
        kind="primary",
        credibility=credibility,
        rollup=rollup,
        topics=("tools",) if rollup else (),
        enabled=enabled,
    )


def article(
    title: str, source_id: str = "blog", days_ago: float = 1, snippet: str = ""
) -> Article:
    return Article(
        source_id=source_id,
        title=title,
        url=f"https://example.com/{source_id}/{quote(title)}",
        published_at=NOW - timedelta(days=days_ago),
        fetched_at=NOW,
        snippet=snippet,
    )


def digest_of(
    connection: sqlite3.Connection,
    preferences: Preferences,
    articles: list[Article],
    sources: list[Source],
) -> Digest:
    store_articles(connection, articles)
    return build_digest(connection, Settings(tuple(sources), preferences, None), NOW)


def headlines(digest: Digest) -> list[tuple[str, list[str]]]:
    return [
        (section.label, [item.headline for item in section.items])
        for section in digest.sections
    ]


def with_min_score(preferences: Preferences, min_score: float) -> Preferences:
    scoring = Scoring(min_score=min_score, weights=preferences.scoring.weights)
    return preferences.model_copy(update={"scoring": scoring})


def test_articles_outside_the_window_or_from_disabled_sources_are_left_out(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    digest = digest_of(
        connection,
        preferences,
        [
            article("Old agents", days_ago=8),
            article("New agents"),
            article("Muted agents", source_id="muted"),
        ],
        [source(), source("muted", enabled=False)],
    )

    assert headlines(digest) == [("Tools", ["New agents"])]
    assert (digest.collected, digest.considered, digest.selected) == (1, 1, 1)


def test_three_releases_from_a_rollup_source_become_one_item(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    releases = [
        article(f"v{number}", source_id="releases", days_ago=4 - number)
        for number in (1, 2, 3)
    ]

    digest = digest_of(
        connection, preferences, releases, [source("releases", rollup=True)]
    )

    [section] = digest.sections
    [item] = section.items
    assert (item.headline, item.url, item.rollup_label) == (
        "v3",
        releases[2].url,
        "3 releases: v1 – v3",
    )


def test_a_single_release_has_no_rollup_label(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    digest = digest_of(
        connection,
        preferences,
        [article("v1", source_id="releases")],
        [source("releases", rollup=True)],
    )

    assert digest.sections[0].items[0].rollup_label is None


@pytest.mark.parametrize(("min_score", "expected"), [(0.0, 3), (0.55, 2), (0.9, 1)])
def test_the_number_of_items_follows_min_score(
    connection: sqlite3.Connection,
    preferences: Preferences,
    min_score: float,
    expected: int,
) -> None:
    articles = [
        article("Claude Code agents"),  # 3 matches, credibility 5: 1.0
        article("Agents"),  # 1 match, credibility 5: 0.567
        article("Agents", source_id="noisy"),  # 1 match, credibility 1: 0.217
    ]

    digest = digest_of(
        connection,
        with_min_score(preferences, min_score),
        articles,
        [source(), source("noisy", credibility=1)],
    )

    assert digest.selected == expected


def test_items_are_ordered_by_score_and_topics_by_their_best_item(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    articles = [
        article("Claude", days_ago=3),  # models, 0.567
        article("Agents", source_id="noisy", days_ago=2),  # tools, 0.217
        article("Git agents", days_ago=1),  # tools, 0.783
    ]

    digest = digest_of(
        connection,
        with_min_score(preferences, 0.0),
        articles,
        [source(), source("noisy", credibility=1)],
    )

    assert headlines(digest) == [
        ("Tools", ["Git agents", "Agents"]),
        ("Models", ["Claude"]),
    ]


def test_snippets_become_plain_text_cut_at_a_word() -> None:
    assert (
        plain_text("<p>Fast &amp; <b>small</b></p><p>Next</p>") == "Fast & small Next"
    )
    assert plain_text("one two three", length=8) == "one two…"
    assert plain_text("one two three", length=7) == "one two…"
    assert plain_text("one two", length=7) == "one two"


def test_html_in_titles_and_snippets_is_escaped(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    digest = digest_of(
        connection,
        preferences,
        [
            article(
                "<script>alert(1)</script> agents",
                snippet="&lt;script&gt;alert(2)&lt;/script&gt;",
            )
        ],
        [source()],
    )

    html = render_html(digest)

    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)" in html
    assert "&lt;script&gt;alert(2)" in html


def test_a_week_with_nothing_qualifying_gives_the_quiet_week_note(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    digest = digest_of(
        connection,
        preferences,
        [article("Agents", source_id="noisy")],
        [source("noisy", credibility=1)],
    )

    html = render_html(digest)

    assert "A quiet week: none of the 1 articles considered cleared the bar." in html
    assert "<article>" not in html


def test_the_digest_is_written_under_data_digests_by_its_end_date(
    connection: sqlite3.Connection, preferences: Preferences, tmp_path: Path
) -> None:
    digest = digest_of(connection, preferences, [article("Agents")], [source()])

    path = write_digest(digest, tmp_path)

    assert path == tmp_path / "data" / "digests" / "2026-11-27.html"
    assert path.read_text(encoding="utf-8") == render_html(digest)
