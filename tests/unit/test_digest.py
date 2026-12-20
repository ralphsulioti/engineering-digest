import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
from factories import NOW, WEEK_BEFORE_NOW, article, source

from engineering_digest.digest import (
    Digest,
    DigestItem,
    TopicSection,
    render_html,
    write_digest,
)
from engineering_digest.llm import offline
from engineering_digest.pipeline import build_digest
from engineering_digest.settings import Preferences, Scoring, Settings, Source
from engineering_digest.storage import (
    Article,
    FeedValidators,
    Summary,
    record_failure,
    record_success,
    store_articles,
)


def digest_of(
    connection: sqlite3.Connection,
    preferences: Preferences,
    articles: list[Article],
    sources: list[Source],
) -> Digest:
    store_articles(connection, articles)
    llm = offline(preferences.llm, "keywords only")
    return build_digest(
        connection,
        Settings(tuple(sources), preferences, None),
        llm,
        WEEK_BEFORE_NOW,
        NOW,
    )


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
            article("Old agents", age=timedelta(days=8)),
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
        article(f"v{number}", source_id="releases", age=timedelta(days=4 - number))
        for number in (1, 2, 3)
    ]

    digest = digest_of(
        connection,
        preferences,
        releases,
        [source("releases", rollup=True, topics=("tools",))],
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
        [source("releases", rollup=True, topics=("tools",))],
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
        article("Claude", age=timedelta(days=3)),  # models, 0.567
        article("Agents", source_id="noisy", age=timedelta(days=2)),  # tools, 0.217
        article("Git agents", age=timedelta(days=1)),  # tools, 0.783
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

    assert path == tmp_path / "data" / "digests" / "2026-12-20.html"
    assert path.read_text(encoding="utf-8") == render_html(digest)


def test_a_summarys_fields_render_and_html_from_the_model_is_escaped(
    preferences: Preferences,
) -> None:
    summary = Summary(
        headline="<script>alert(1)</script> Agents ship",
        what_happened="<b>Agents</b> shipped.",
        why_it_matters="It's <i>faster</i>.",
        action="investigate",
        caveats="A vendor's own numbers.",
    )
    item = DigestItem(
        "tools", source(), (article("Agents", snippet="Feed text"),), 1.0, summary
    )
    digest = Digest(
        start=NOW - timedelta(days=7),
        end=NOW,
        sections=(TopicSection("Tools", (item,)),),
        source_count=1,
        collected=1,
        considered=1,
        llm=offline(preferences.llm, "keywords only").report(),
        failing_sources=(),
    )

    html = render_html(digest)

    assert "<script>" not in html and "<b>" not in html and "<i>" not in html
    assert (
        f'<a href="{item.url}">&lt;script&gt;alert(1)&lt;/script&gt; Agents ship</a>'
        in html
    )
    assert "<p>&lt;b&gt;Agents&lt;/b&gt; shipped.</p>" in html
    assert (
        "<p><strong>Why it matters:</strong>"
        " It&#39;s &lt;i&gt;faster&lt;/i&gt;.</p>" in html
    )
    assert '<span class="action investigate">Investigate</span>' in html
    assert '<p class="caveat">Caveat: A vendor&#39;s own numbers.</p>' in html
    assert "Feed text" not in html


def test_without_a_summary_an_item_shows_its_title_and_snippet(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    digest = digest_of(
        connection, preferences, [article("Agents", snippet="Feed text")], [source()]
    )

    html = render_html(digest)

    assert ">Agents</a>" in html and "<p>Feed text</p>" in html
    assert 'class="action' not in html and "Why it matters" not in html


def test_a_source_failing_5_runs_in_a_row_shows_as_a_warning_in_the_footer(
    connection: sqlite3.Connection, preferences: Preferences
) -> None:
    last_success = NOW - timedelta(days=5)
    record_success(connection, "blog", FeedValidators(), last_success)
    for _ in range(5):
        record_failure(connection, "blog", "HTTP 503")
    record_failure(connection, "new", "Not a feed")
    record_failure(connection, "muted", "HTTP 404")
    record_success(connection, "steady", FeedValidators(), NOW)

    digest = digest_of(
        connection,
        preferences,
        [],
        [source(), source("new"), source("steady"), source("muted", enabled=False)],
    )
    html = render_html(digest)

    local = last_success.astimezone()
    assert (
        '<p class="warning">Blog: the last 5 fetches failed (HTTP 503); last success'
        f" {local:%b} {local.day}, {local.year}.</p>" in html
    )
    assert (
        '<p class="warning">New: the last fetch failed (Not a feed); last success never.</p>'
        in html
    )
    assert "Steady" not in html and "Muted" not in html
