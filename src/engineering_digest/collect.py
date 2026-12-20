"""Fetch the enabled feeds, store their new articles and record each source's health."""

import io
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

import feedparser
import httpx

from engineering_digest.normalize import published_at
from engineering_digest.settings import Source
from engineering_digest.storage import (
    Article,
    FeedValidators,
    feed_validators,
    record_failure,
    record_success,
    store_articles,
)

TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class SourceResult:
    """What collecting one source did: how many articles were new, or why it failed."""

    source: Source
    new_articles: int = 0
    error: str | None = None


def collect(
    sources: Iterable[Source],
    connection: sqlite3.Connection,
    now: datetime,
    transport: httpx.BaseTransport | None = None,
) -> list[SourceResult]:
    """Collect each enabled source in turn; `transport` stands in for the network in tests."""
    with httpx.Client(
        transport=transport, timeout=TIMEOUT_SECONDS, follow_redirects=True
    ) as client:
        return [
            _collect_source(source, connection, client, now)
            for source in sources
            if source.enabled
        ]


def _collect_source(
    source: Source,
    connection: sqlite3.Connection,
    client: httpx.Client,
    now: datetime,
) -> SourceResult:
    """Collect one source; a failure is recorded and returned, never raised."""
    validators: FeedValidators = feed_validators(connection, source.id)
    try:
        response = client.get(str(source.url), headers=_conditional_headers(validators))
    except httpx.RequestError as error:
        return _failed(connection, source, f"{type(error).__name__}: {error}")

    if response.status_code == httpx.codes.NOT_MODIFIED:
        record_success(connection, source.id, validators, now)
        return SourceResult(source)
    if not response.is_success:
        return _failed(connection, source, f"HTTP {response.status_code}")

    # A stream, because feedparser opens a bytes body as a file path if one exists.
    feed: feedparser.FeedParserDict = feedparser.parse(
        io.BytesIO(response.content),
        response_headers={**response.headers, "content-location": str(response.url)},
    )
    if not feed.get("version"):
        return _failed(connection, source, "Not a feed")

    articles: list[Article] = [
        article
        for entry in feed.entries
        if (article := _article(source, entry, now)) is not None
    ]
    new_articles: int = store_articles(connection, articles)
    record_success(
        connection,
        source.id,
        FeedValidators(
            response.headers.get("etag"), response.headers.get("last-modified")
        ),
        now,
    )
    return SourceResult(source, new_articles)


def _conditional_headers(validators: FeedValidators) -> dict[str, str]:
    headers: dict[str, str | None] = {
        "If-None-Match": validators.etag,
        "If-Modified-Since": validators.last_modified,
    }
    return {name: value for name, value in headers.items() if value}


def _article(
    source: Source, entry: feedparser.FeedParserDict, now: datetime
) -> Article | None:
    """The article for `entry`; None without a title or an http(s) link, since links go into HTML."""
    title: str = entry.get("title", "")
    link: str = entry.get("link", "")
    if not title or urlsplit(link).scheme not in ("http", "https"):
        return None
    return Article(
        source_id=source.id,
        title=title,
        url=link,
        published_at=published_at(entry),
        fetched_at=now,
        snippet=entry.get("summary", ""),
    )


def _failed(connection: sqlite3.Connection, source: Source, error: str) -> SourceResult:
    record_failure(connection, source.id, error)
    return SourceResult(source, error=error)
