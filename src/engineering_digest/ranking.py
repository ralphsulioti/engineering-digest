"""Keyword ranking: whether an article is a candidate for the digest, its topic and its score."""

import re
from dataclasses import dataclass
from functools import cache

from engineering_digest.settings import Preferences, ScoreWeights, Source
from engineering_digest.storage import Article

# This many matched keywords, or more, give an article full relevance.
FULL_RELEVANCE_MATCHES = 3

# A pre-release title has a version number and a marker, as in "0.174.0-alpha.9",
# "3.15.0a2" or "Python 3.16.0 alpha 2"; an article that only mentions "beta" has no version.
_VERSION = re.compile(r"\d+\.\d+")
_PRERELEASE_MARKER = re.compile(
    r"\b(alpha|beta|rc|candidate|preview)\d*\b|\d(a|b|rc)\d", re.IGNORECASE
)


@dataclass(frozen=True)
class RankedArticle:
    """A candidate for the digest: the article, its source, its topic's id and its score."""

    article: Article
    source: Source
    topic: str
    score: float


def rank(
    article: Article, source: Source, preferences: Preferences
) -> RankedArticle | None:
    """`article` with its topic and score; None if it's excluded, a pre-release or off-topic."""
    title = article.title
    if any(_keyword(keyword).search(title) for keyword in preferences.exclude_keywords):
        return None
    if preferences.skip_prerelease_versions and _is_prerelease(title):
        return None

    matches: dict[str, int] = {
        topic_id: sum(
            1 for keyword in topic.keywords if _keyword(keyword).search(title)
        )
        for topic_id, topic in preferences.topics.items()
    }
    if any(matches.values()):
        # max keeps the first of equal counts, so ties go to the topic listed first.
        topic: str = max(matches, key=matches.__getitem__)
        matched_keywords: int = sum(matches.values())
    elif source.topics:
        topic, matched_keywords = source.topics[0], 1
    else:
        return None
    return RankedArticle(
        article,
        source,
        topic,
        score(matched_keywords, source.credibility, preferences.scoring.weights),
    )


def score(matched_keywords: int, credibility: int, weights: ScoreWeights) -> float:
    """From 0 to 1: relevance (matched keywords) and credibility (1-5), each scaled to 0-1 and weighted."""
    relevance = min(matched_keywords, FULL_RELEVANCE_MATCHES) / FULL_RELEVANCE_MATCHES
    weighted = (
        weights.relevance * relevance + weights.credibility * (credibility - 1) / 4
    )
    # Rounded, so a score equal to min_score on paper isn't lost to floating-point error.
    return round(weighted, 3)


def _is_prerelease(title: str) -> bool:
    return bool(_VERSION.search(title) and _PRERELEASE_MARKER.search(title))


@cache
def _keyword(keyword: str) -> re.Pattern[str]:
    """The pattern for one keyword, matched as config/preferences.yaml describes."""
    ending = r"\w*" if keyword.endswith("*") else ""
    return re.compile(
        rf"(?<!\w){re.escape(keyword.removesuffix('*'))}{ending}(?!\w)", re.IGNORECASE
    )
