"""The digest: the window's articles that clear min_score, grouped by topic and written as HTML."""

import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from engineering_digest.ranking import RankedArticle, rank
from engineering_digest.settings import PROJECT_ROOT, Settings, Topic
from engineering_digest.storage import articles_published_between

TEMPLATES_DIR = Path("templates")
DIGESTS_DIR = Path("data/digests")
SNIPPET_LENGTH = 300

# Tags whose start or end separates words, so "<p>a</p><p>b</p>" reads "a b".
_BLOCK_TAGS = frozenset(
    {"p", "br", "div", "li", "ul", "ol", "blockquote", "pre", "tr", "td", "th"}
    | {f"h{level}" for level in range(1, 7)}
)


@dataclass(frozen=True)
class DigestItem:
    """One entry; a rollup shows its newest article, and `rollup_label` names the releases it covers."""

    topic: str
    headline: str
    url: str
    source_name: str
    rollup_label: str | None
    published_at: datetime
    snippet: str
    score: float


@dataclass(frozen=True)
class TopicSection:
    label: str
    items: tuple[DigestItem, ...]


@dataclass(frozen=True)
class Digest:
    """The sections for the window from `start` to `end`, and the counts the footer shows."""

    start: datetime
    end: datetime
    sections: tuple[TopicSection, ...]
    source_count: int
    collected: int
    considered: int

    @property
    def selected(self) -> int:
        return sum(len(section.items) for section in self.sections)


def build_digest(
    connection: sqlite3.Connection, settings: Settings, now: datetime
) -> Digest:
    """The digest of the enabled sources' articles from the `digest_interval_days` up to `now`."""
    preferences = settings.preferences
    start: datetime = now - timedelta(days=preferences.digest_interval_days)
    sources = {source.id: source for source in settings.sources if source.enabled}
    articles = [
        article
        for article in articles_published_between(connection, start, now)
        if article.source_id in sources
    ]
    ranked: list[RankedArticle] = [
        candidate
        for article in articles
        if (candidate := rank(article, sources[article.source_id], preferences))
    ]
    items: list[DigestItem] = [
        item for item in _items(ranked) if item.score >= preferences.scoring.min_score
    ]
    return Digest(
        start=start,
        end=now,
        sections=_sections(items, preferences.topics),
        source_count=len(sources),
        collected=len(articles),
        considered=len(ranked),
    )


def plain_text(html: str, length: int = SNIPPET_LENGTH) -> str:
    """The text of `html` with whitespace collapsed; cut at a word, with "…", if over `length`."""
    parser = _TextParser()
    parser.feed(html)
    parser.close()
    text = " ".join("".join(parser.parts).split())
    if len(text) <= length:
        return text
    return text[: length + 1].rsplit(" ", 1)[0] + "…"


def render_html(digest: Digest) -> str:
    environment = Environment(
        loader=FileSystemLoader(PROJECT_ROOT / TEMPLATES_DIR),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["day"] = _day
    return environment.get_template("digest.html.j2").render(digest=digest)


def write_digest(digest: Digest, root: Path = PROJECT_ROOT) -> Path:
    """Write `digest` to data/digests/YYYY-MM-DD.html under `root`, dated by its end; returns the path."""
    path = root / DIGESTS_DIR / f"{digest.end.astimezone():%Y-%m-%d}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(digest), encoding="utf-8")
    return path


def _items(ranked: list[RankedArticle]) -> list[DigestItem]:
    """One item per article, except that each rollup source's articles share one."""
    groups: dict[str, list[RankedArticle]] = defaultdict(list)
    for candidate in ranked:
        key = candidate.source.id if candidate.source.rollup else candidate.article.id
        groups[key].append(candidate)
    return [_item(group) for group in groups.values()]


def _item(group: list[RankedArticle]) -> DigestItem:
    """The item for `group`, which is oldest first; it scores as its best article."""
    oldest, newest = group[0], group[-1]
    rollup_label: str | None = (
        f"{len(group)} releases: {oldest.article.title} – {newest.article.title}"
        if len(group) > 1
        else None
    )
    return DigestItem(
        topic=newest.topic,
        headline=newest.article.title,
        url=newest.article.canonical_url,
        source_name=newest.source.name,
        rollup_label=rollup_label,
        published_at=newest.article.published_or_fetched_at,
        snippet=plain_text(newest.article.snippet),
        score=max(candidate.score for candidate in group),
    )


def _sections(
    items: list[DigestItem], topics: dict[str, Topic]
) -> tuple[TopicSection, ...]:
    """Each topic's items, best first, newest first among equals; topics follow their best item."""
    by_topic: dict[str, list[DigestItem]] = defaultdict(list)
    for item in sorted(
        items, key=lambda item: (item.score, item.published_at), reverse=True
    ):
        by_topic[item.topic].append(item)
    return tuple(
        TopicSection(topics[topic].label, tuple(topic_items))
        for topic, topic_items in by_topic.items()
    )


def _day(moment: datetime, with_year: bool = False) -> str:
    """The date of `moment` in local time, as "Nov 27" or "Nov 27, 2026"."""
    local = moment.astimezone()
    day = f"{local:%b} {local.day}"
    return f"{day}, {local.year}" if with_year else day


class _TextParser(HTMLParser):
    """Collects the text of an HTML fragment, with a space at each block tag."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append(" ")
