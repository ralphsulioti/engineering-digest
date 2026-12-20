"""The digest's items and sections, and the HTML they're written as."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from engineering_digest.llm import LLMReport, dollars
from engineering_digest.normalize import plain_text
from engineering_digest.ranking import RankedArticle
from engineering_digest.settings import PROJECT_ROOT, Source, Topic
from engineering_digest.storage import Article, SourceFailure, Summary

TEMPLATES_DIR = Path("templates")
DIGESTS_DIR = Path("data/digests")
SNIPPET_LENGTH = 300


@dataclass(frozen=True)
class DigestItem:
    """One entry: its articles newest first (a rollup has several), and its topic, score and summary."""

    topic: str
    source: Source
    articles: tuple[Article, ...]
    score: float
    summary: Summary | None = None

    @property
    def newest(self) -> Article:
        return self.articles[0]

    @property
    def headline(self) -> str:
        """The summary's headline, or without a summary, the newest article's title."""
        return self.summary.headline if self.summary else self.newest.title

    @property
    def url(self) -> str:
        return self.newest.canonical_url

    @property
    def rollup_label(self) -> str | None:
        """For a rollup, the releases it covers, as "3 releases: v1 – v3"."""
        if len(self.articles) == 1:
            return None
        oldest = self.articles[-1]
        return f"{len(self.articles)} releases: {oldest.title} – {self.newest.title}"

    @property
    def published_at(self) -> datetime:
        return self.newest.published_or_fetched_at

    @property
    def snippet(self) -> str:
        return plain_text(self.newest.snippet, SNIPPET_LENGTH)


@dataclass(frozen=True)
class TopicSection:
    label: str
    items: tuple[DigestItem, ...]


@dataclass(frozen=True)
class Digest:
    """The sections for the window from `start` to `end`, and the counts, LLM usage and failing sources the footer shows."""

    start: datetime
    end: datetime
    sections: tuple[TopicSection, ...]
    source_count: int
    collected: int
    considered: int
    llm: LLMReport
    failing_sources: tuple[tuple[Source, SourceFailure], ...]

    @property
    def items(self) -> tuple[DigestItem, ...]:
        return tuple(item for section in self.sections for item in section.items)

    @property
    def selected(self) -> int:
        return len(self.items)


def group_items(ranked: Iterable[RankedArticle]) -> list[DigestItem]:
    """One item per article, except that each rollup source's articles share one.

    `ranked` is oldest first. A rollup item takes its newest article's topic and its best score.
    """
    groups: dict[str, list[RankedArticle]] = defaultdict(list)
    for candidate in ranked:
        key = candidate.source.id if candidate.source.rollup else candidate.article.id
        groups[key].append(candidate)
    return [
        DigestItem(
            topic=group[-1].topic,
            source=group[-1].source,
            articles=tuple(candidate.article for candidate in reversed(group)),
            score=max(candidate.score for candidate in group),
        )
        for group in groups.values()
    ]


def best_first(items: Iterable[DigestItem]) -> list[DigestItem]:
    """`items` by score, highest first, and newest first among equal scores."""
    return sorted(items, key=lambda item: (item.score, item.published_at), reverse=True)


def sections(
    items: Sequence[DigestItem], topics: dict[str, Topic]
) -> tuple[TopicSection, ...]:
    """`items`, which are best first, grouped by topic; topics follow their best item."""
    by_topic: dict[str, list[DigestItem]] = defaultdict(list)
    for item in items:
        by_topic[item.topic].append(item)
    return tuple(
        TopicSection(topics[topic].label, tuple(topic_items))
        for topic, topic_items in by_topic.items()
    )


def render_html(digest: Digest) -> str:
    environment = Environment(
        loader=FileSystemLoader(PROJECT_ROOT / TEMPLATES_DIR),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["day"] = _day
    environment.filters["dollars"] = dollars
    return environment.get_template("digest.html.j2").render(digest=digest)


def write_digest(digest: Digest, root: Path = PROJECT_ROOT) -> Path:
    """Write `digest` to data/digests/YYYY-MM-DD.html under `root`, dated by its end; returns the path."""
    path = root / DIGESTS_DIR / f"{digest.end.astimezone():%Y-%m-%d}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(digest), encoding="utf-8")
    return path


def _day(moment: datetime, with_year: bool = False) -> str:
    """The date of `moment` in local time, as "Nov 27" or "Nov 27, 2026"."""
    local = moment.astimezone()
    day = f"{local:%b} {local.day}"
    return f"{day}, {local.year}" if with_year else day
