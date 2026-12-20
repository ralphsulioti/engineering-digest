"""Made-up sources and articles for tests, around a fixed NOW."""

from datetime import UTC, datetime, timedelta
from urllib.parse import quote

from pydantic import HttpUrl

from engineering_digest.settings import Source
from engineering_digest.storage import Article

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
# The start of a digest window of a week, ending at NOW.
WEEK_BEFORE_NOW = NOW - timedelta(days=7)


def source(
    source_id: str = "blog",
    credibility: int = 5,
    rollup: bool = False,
    enabled: bool = True,
    topics: tuple[str, ...] = (),
) -> Source:
    return Source(
        id=source_id,
        name=source_id.title(),
        url=HttpUrl(f"https://{source_id}.example.com/feed.xml"),
        kind="primary",
        credibility=credibility,
        rollup=rollup,
        topics=topics,
        enabled=enabled,
    )


def article(
    title: str,
    source_id: str = "blog",
    age: timedelta = timedelta(hours=1),
    snippet: str = "",
) -> Article:
    """An article published `age` before NOW."""
    return Article(
        source_id=source_id,
        title=title,
        url=f"https://example.com/{source_id}/{quote(title)}",
        published_at=NOW - age,
        fetched_at=NOW,
        snippet=snippet,
    )
