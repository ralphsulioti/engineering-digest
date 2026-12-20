"""Building a digest: the window's candidates, the sorting pass, ranking, selection and summaries."""

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

from engineering_digest.assess import assess
from engineering_digest.digest import (
    Digest,
    DigestItem,
    best_first,
    group_items,
    sections,
)
from engineering_digest.llm import LLM
from engineering_digest.ranking import RankedArticle, is_candidate, rank
from engineering_digest.settings import Settings
from engineering_digest.storage import articles_published_between
from engineering_digest.summarize import summarize


@dataclass(frozen=True)
class Selection:
    """The items for the window from `start` to `end` that clear min_score, best first, and the counts."""

    start: datetime
    end: datetime
    items: tuple[DigestItem, ...]
    source_count: int
    collected: int
    considered: int


def select_items(
    connection: sqlite3.Connection, settings: Settings, llm: LLM, now: datetime
) -> Selection:
    """The enabled sources' items from the last `digest_interval_days` up to `now` that clear min_score."""
    preferences = settings.preferences
    start: datetime = now - timedelta(days=preferences.digest_interval_days)
    sources = {source.id: source for source in settings.sources if source.enabled}
    articles = [
        article
        for article in articles_published_between(connection, start, now)
        if article.source_id in sources
    ]
    candidates = [article for article in articles if is_candidate(article, preferences)]
    assessments = assess(connection, candidates, sources, preferences, llm, now)
    ranked: list[RankedArticle] = [
        ranked_article
        for article in candidates
        if (
            ranked_article := rank(
                article,
                sources[article.source_id],
                preferences,
                assessments.get(article.id),
            )
        )
    ]
    items = [
        item
        for item in group_items(ranked)
        if item.score >= preferences.scoring.min_score
    ]
    return Selection(
        start=start,
        end=now,
        items=tuple(best_first(items)),
        source_count=len(sources),
        collected=len(articles),
        considered=len(ranked),
    )


def build_digest(
    connection: sqlite3.Connection, settings: Settings, llm: LLM, now: datetime
) -> Digest:
    """The digest of `select_items`, with summaries."""
    selection = select_items(connection, settings, llm, now)
    items = summarize(connection, selection.items, llm, now)
    return Digest(
        start=selection.start,
        end=selection.end,
        sections=sections(items, settings.preferences.topics),
        source_count=selection.source_count,
        collected=selection.collected,
        considered=selection.considered,
        llm=llm.report(),
    )
