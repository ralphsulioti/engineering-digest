"""The SQLite database in data/digest.db: articles, source health and digests."""

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from engineering_digest.normalize import article_id, clean_url
from engineering_digest.settings import PROJECT_ROOT

DATABASE_FILE = Path("data/digest.db")

# Times are ISO 8601 text in UTC.
_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS articles (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    canonical_url TEXT NOT NULL,
    published_at TEXT,
    fetched_at TEXT NOT NULL,
    snippet TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS source_health (
    source_id TEXT PRIMARY KEY,
    etag TEXT,
    last_modified TEXT,
    last_success_at TEXT,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    last_error TEXT
) STRICT;

CREATE TABLE IF NOT EXISTS digests (
    id INTEGER PRIMARY KEY,
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    created_at TEXT NOT NULL,
    html_path TEXT NOT NULL,
    sent_at TEXT
) STRICT;

CREATE TABLE IF NOT EXISTS digest_items (
    digest_id INTEGER NOT NULL REFERENCES digests (id),
    article_id TEXT NOT NULL REFERENCES articles (id),
    position INTEGER NOT NULL,
    rating TEXT CHECK (rating IN ('useful', 'meh', 'known')),
    PRIMARY KEY (digest_id, article_id)
) STRICT;
"""


@dataclass(frozen=True)
class Article:
    """A feed entry as stored; `url` is the link as the feed gives it, and times are in UTC."""

    source_id: str
    title: str
    url: str
    published_at: datetime | None
    fetched_at: datetime
    snippet: str

    @property
    def canonical_url(self) -> str:
        return clean_url(self.url)

    @property
    def id(self) -> str:
        return article_id(self.url)


def open_database(root: Path = PROJECT_ROOT) -> sqlite3.Connection:
    """Open data/digest.db under `root`, creating the folder, file and tables if they're missing."""
    path = root / DATABASE_FILE
    path.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(path)
    connection.executescript(_SCHEMA)
    return connection


def store_articles(connection: sqlite3.Connection, articles: Iterable[Article]) -> int:
    """Insert the articles that aren't stored yet; returns how many were new."""
    with connection:
        cursor = connection.executemany(
            "INSERT INTO articles (id, source_id, title, url, canonical_url,"
            " published_at, fetched_at, snippet) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (id) DO NOTHING",
            (
                (
                    article.id,
                    article.source_id,
                    article.title,
                    article.url,
                    article.canonical_url,
                    article.published_at.isoformat() if article.published_at else None,
                    article.fetched_at.isoformat(),
                    article.snippet,
                )
                for article in articles
            ),
        )
    return cursor.rowcount
