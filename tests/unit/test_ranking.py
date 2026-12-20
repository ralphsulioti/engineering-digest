import pytest
from factories import article, source

from engineering_digest.ranking import (
    RankedArticle,
    assessed_relevance,
    is_candidate,
    keyword_relevance,
    rank,
    score,
)
from engineering_digest.settings import Preferences, ScoreWeights
from engineering_digest.storage import Assessment

WEIGHTS = ScoreWeights(relevance=0.65, credibility=0.35)


def ranked(
    title: str,
    preferences: Preferences,
    topics: tuple[str, ...] = (),
    assessment: Assessment | None = None,
) -> RankedArticle | None:
    """`rank` for an article titled `title` from a credibility-5 source with `topics`."""
    return rank(article(title), source(topics=topics), preferences, assessment)


def candidate(title: str, preferences: Preferences) -> bool:
    return is_candidate(article(title), preferences)


def topic_of(title: str, preferences: Preferences) -> str | None:
    result = ranked(title, preferences)
    return result.topic if result else None


def test_keywords_match_whole_words_ignoring_case(preferences: Preferences) -> None:
    assert topic_of("Coding AGENTS everywhere", preferences) == "tools"
    assert topic_of("Git 3.0 is out", preferences) == "tools"
    assert topic_of("GitHub ships a new dashboard", preferences) is None
    assert topic_of("Agency pricing explained", preferences) is None


def test_an_excluded_keyword_drops_an_article(preferences: Preferences) -> None:
    assert not candidate("Agents in production: a webinar", preferences)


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
    assert not candidate(title, preferences)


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
    assert candidate(title, preferences)


def test_pre_releases_are_kept_when_the_setting_is_off(
    preferences: Preferences,
) -> None:
    keep_all = preferences.model_copy(update={"skip_prerelease_versions": False})

    assert candidate("0.174.0-alpha.9", keep_all)


def test_a_title_without_keywords_takes_its_sources_topic_as_one_match(
    preferences: Preferences,
) -> None:
    result = ranked("v2.1.332", preferences, topics=("models",))

    assert result is not None
    assert (result.topic, result.score) == (
        "models",
        score(keyword_relevance(1), 5, WEIGHTS),
    )


def test_the_topic_with_most_matches_wins_and_ties_go_to_the_first(
    preferences: Preferences,
) -> None:
    # "Claude Code" and "agents" match tools; "Claude" matches models.
    assert topic_of("Claude Code agents", preferences) == "tools"
    # One match each: tools is listed first.
    assert topic_of("Claude and agents", preferences) == "tools"


def test_the_score_counts_every_matched_keyword(preferences: Preferences) -> None:
    result = ranked("Claude Code agents", preferences)

    assert result is not None and result.score == score(
        keyword_relevance(3), 5, WEIGHTS
    )


@pytest.mark.parametrize(
    ("matched_keywords", "credibility", "expected"),
    [
        (1, 5, 0.567),  # 0.65 / 3 + 0.35
        (2, 3, 0.608),  # 0.65 * 2 / 3 + 0.35 / 2
        (5, 1, 0.65),  # relevance is capped at 3 matches
        (0, 1, 0.0),
    ],
)
def test_keyword_score_worked_out_by_hand(
    matched_keywords: int, credibility: int, expected: float
) -> None:
    assert score(keyword_relevance(matched_keywords), credibility, WEIGHTS) == expected


def test_an_assessment_sets_the_topic_and_score_in_place_of_keywords(
    preferences: Preferences,
) -> None:
    # "Claude Code agents" would go to tools with full keyword relevance.
    assessment = Assessment(topic="models", relevance=3, impact=5, reason="Why")

    result = ranked("Claude Code agents", preferences, assessment=assessment)

    assert result is not None
    assert (result.topic, result.score) == ("models", score(0.5, 5, WEIGHTS))


def test_an_assessed_article_needs_no_topic_keyword(preferences: Preferences) -> None:
    assessment = Assessment(topic="tools", relevance=5, impact=1, reason="Why")

    assert ranked("A title with no keyword", preferences) is None
    result = ranked("A title with no keyword", preferences, assessment=assessment)
    assert result is not None and result.score == 1.0


@pytest.mark.parametrize(
    ("rating", "credibility", "expected"),
    [
        (5, 5, 1.0),
        (
            3,
            4,
            0.587,
        ),  # 0.65 / 2 + 0.35 * 3 / 4 = 0.5875, a float just under: clears 0.55
        (3, 3, 0.5),  # 0.65 / 2 + 0.35 / 2: doesn't
        (4, 3, 0.663),  # 0.65 * 3 / 4 + 0.35 / 2
        (1, 5, 0.35),
    ],
)
def test_assessed_score_worked_out_by_hand(
    rating: int, credibility: int, expected: float
) -> None:
    assert score(assessed_relevance(rating), credibility, WEIGHTS) == expected
