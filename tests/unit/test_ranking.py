from datetime import UTC, datetime

import pytest
from pydantic import HttpUrl

from engineering_digest.ranking import RankedArticle, rank, score
from engineering_digest.settings import Preferences, ScoreWeights, Source
from engineering_digest.storage import Article

WEIGHTS = ScoreWeights(relevance=0.65, credibility=0.35)


def source(topics: tuple[str, ...] = ()) -> Source:
    return Source(
        id="blog",
        name="Blog",
        url=HttpUrl("https://example.com/feed.xml"),
        kind="primary",
        credibility=5,
        topics=topics,
    )


def ranked(
    title: str, preferences: Preferences, topics: tuple[str, ...] = ()
) -> RankedArticle | None:
    """`rank` for an article titled `title` from a credibility-5 source with `topics`."""
    article = Article(
        source_id="blog",
        title=title,
        url="https://example.com/story",
        published_at=None,
        fetched_at=datetime(2026, 11, 27, tzinfo=UTC),
        snippet="",
    )
    return rank(article, source(topics), preferences)


def topic_of(title: str, preferences: Preferences) -> str | None:
    result = ranked(title, preferences)
    return result.topic if result else None


def test_keywords_match_whole_words_ignoring_case(preferences: Preferences) -> None:
    assert topic_of("Coding AGENTS everywhere", preferences) == "tools"
    assert topic_of("Git 3.0 is out", preferences) == "tools"
    assert topic_of("GitHub ships a new dashboard", preferences) is None
    assert topic_of("Agency pricing explained", preferences) is None


def test_an_excluded_keyword_drops_an_article(preferences: Preferences) -> None:
    assert topic_of("Agents in production: a webinar", preferences) is None


@pytest.mark.parametrize(
    "title",
    [
        "0.174.0-alpha.9",
        "Python 3.16.0 alpha 2 is now available",
        "Python 3.15.0 candidate 3 is here!",
        "3.15.0a2",
        "4.0.0-rc1",
    ],
)
def test_pre_releases_are_dropped(title: str, preferences: Preferences) -> None:
    assert ranked(title, preferences, topics=("tools",)) is None


@pytest.mark.parametrize(
    "title",
    [
        "Python 3.15.0 (final) is here!",
        "v2.1.332",
        "Copilot code review is in public beta",
    ],
)
def test_final_releases_and_versionless_betas_are_kept(
    title: str, preferences: Preferences
) -> None:
    assert ranked(title, preferences, topics=("tools",)) is not None


def test_pre_releases_are_kept_when_the_setting_is_off(
    preferences: Preferences,
) -> None:
    keep_all = preferences.model_copy(update={"skip_prerelease_versions": False})

    assert ranked("0.174.0-alpha.9", keep_all, topics=("tools",)) is not None


def test_a_title_without_keywords_takes_its_sources_topic_as_one_match(
    preferences: Preferences,
) -> None:
    result = ranked("v2.1.332", preferences, topics=("models",))

    assert result is not None
    assert (result.topic, result.score) == ("models", score(1, 5, WEIGHTS))


def test_the_topic_with_most_matches_wins_and_ties_go_to_the_first(
    preferences: Preferences,
) -> None:
    # "Claude Code" and "agents" match tools; "Claude" matches models.
    assert topic_of("Claude Code agents", preferences) == "tools"
    # One match each: tools is listed first.
    assert topic_of("Claude and agents", preferences) == "tools"


def test_the_score_counts_every_matched_keyword(preferences: Preferences) -> None:
    result = ranked("Claude Code agents", preferences)

    assert result is not None and result.score == score(3, 5, WEIGHTS)


@pytest.mark.parametrize(
    ("matched_keywords", "credibility", "expected"),
    [
        (1, 5, 0.567),  # 0.65 / 3 + 0.35
        (2, 3, 0.608),  # 0.65 * 2 / 3 + 0.35 / 2
        (5, 1, 0.65),  # relevance is capped at 3 matches
        (0, 1, 0.0),
    ],
)
def test_score_worked_out_by_hand(
    matched_keywords: int, credibility: int, expected: float
) -> None:
    assert score(matched_keywords, credibility, WEIGHTS) == expected
