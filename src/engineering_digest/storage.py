"""The SQLite database in data/digest.db: articles, source health, the LLM's results and digests."""

import json
import secrets
import sqlite3
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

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

-- The LLM's work, keyed so that a rerun with the same model and prompt never pays for it twice.
CREATE TABLE IF NOT EXISTS assessments (
    article_id TEXT NOT NULL REFERENCES articles (id),
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    topic TEXT NOT NULL,
    relevance INTEGER NOT NULL CHECK (relevance BETWEEN 1 AND 5),
    impact INTEGER NOT NULL CHECK (impact BETWEEN 1 AND 5),
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (article_id, model, prompt_version)
) STRICT;

CREATE TABLE IF NOT EXISTS summaries (
    article_id TEXT NOT NULL REFERENCES articles (id),
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    headline TEXT NOT NULL,
    what_happened TEXT NOT NULL,
    why_it_matters TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('try', 'investigate', 'monitor')),
    caveats TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (article_id, model, prompt_version)
) STRICT;

-- One row per command that holds the run lock; a stage it didn't reach leaves its columns NULL.
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    command TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    new_articles INTEGER,
    failed_sources INTEGER,
    considered INTEGER,
    selected INTEGER,
    digest_id INTEGER REFERENCES digests (id),
    llm_requests INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    estimated_cost REAL,
    error TEXT
) STRICT;

-- At most one row: the lock held by the command that's running, so two can't overlap.
CREATE TABLE IF NOT EXISTS run_lock (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    token TEXT NOT NULL,
    locked_at TEXT NOT NULL
) STRICT;
"""

# A lock older than this was left by a run that crashed or was killed, so the next run takes it.
# It's well over the longest run (a few minutes) and under the day between scheduled runs.
RUN_LOCK_STALE_AFTER = timedelta(hours=6)

type Action = Literal["try", "investigate", "monitor"]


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

    @property
    def published_or_fetched_at(self) -> datetime:
        return self.published_at or self.fetched_at


@dataclass(frozen=True)
class Assessment:
    """The LLM's rating of one article: its topic's id, relevance and impact (1-5) and why."""

    topic: str
    relevance: int
    impact: int
    reason: str


@dataclass(frozen=True)
class Summary:
    """The LLM's digest entry for one item."""

    headline: str
    what_happened: str
    why_it_matters: str
    action: Action
    caveats: str


# Each LLM result type's table; its columns are the type's fields.
_RESULT_TABLES: dict[type, str] = {Assessment: "assessments", Summary: "summaries"}


@dataclass(frozen=True)
class FeedValidators:
    """The ETag and Last-Modified values a feed last sent, for a conditional request."""

    etag: str | None = None
    last_modified: str | None = None


@dataclass(frozen=True)
class SourceFailure:
    """A source whose latest fetches failed: how many in a row, its last success and the last error."""

    source_id: str
    consecutive_failures: int
    last_success_at: datetime | None
    last_error: str


@dataclass
class RunStats:
    """What a run did, for its row in `runs`; None for a stage it didn't reach."""

    new_articles: int | None = None
    failed_sources: int | None = None
    considered: int | None = None
    selected: int | None = None
    digest_id: int | None = None
    llm_requests: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost: float | None = None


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


def articles_published_between(
    connection: sqlite3.Connection, start: datetime, end: datetime
) -> list[Article]:
    """The articles published (or, with no date, fetched) from `start` up to `end`, oldest first."""
    # Stored times are UTC text, which sorts in time order against other UTC text.
    rows: list[tuple[str, str, str, str | None, str, str]] = connection.execute(
        "SELECT source_id, title, url, published_at, fetched_at, snippet FROM ("
        " SELECT *, coalesce(published_at, fetched_at) AS dated_at FROM articles)"
        " WHERE dated_at >= ? AND dated_at < ? ORDER BY dated_at",
        (start.astimezone(UTC).isoformat(), end.astimezone(UTC).isoformat()),
    ).fetchall()
    return [
        Article(
            source_id=source_id,
            title=title,
            url=url,
            published_at=datetime.fromisoformat(published) if published else None,
            fetched_at=datetime.fromisoformat(fetched),
            snippet=snippet,
        )
        for source_id, title, url, published, fetched, snippet in rows
    ]


def feed_validators(connection: sqlite3.Connection, source_id: str) -> FeedValidators:
    """The validators stored for `source_id`; empty if it has never been fetched."""
    row: tuple[str | None, str | None] | None = connection.execute(
        "SELECT etag, last_modified FROM source_health WHERE source_id = ?",
        (source_id,),
    ).fetchone()
    return FeedValidators(*row) if row else FeedValidators()


def record_success(
    connection: sqlite3.Connection,
    source_id: str,
    validators: FeedValidators,
    now: datetime,
) -> None:
    """Record a successful fetch of `source_id`: store its validators and clear its failures."""
    with connection:
        connection.execute(
            "INSERT INTO source_health (source_id, etag, last_modified,"
            " last_success_at, consecutive_failures, last_error)"
            " VALUES (?, ?, ?, ?, 0, NULL)"
            " ON CONFLICT (source_id) DO UPDATE SET etag = excluded.etag,"
            " last_modified = excluded.last_modified,"
            " last_success_at = excluded.last_success_at,"
            " consecutive_failures = 0, last_error = NULL",
            (source_id, validators.etag, validators.last_modified, now.isoformat()),
        )


def record_failure(connection: sqlite3.Connection, source_id: str, error: str) -> None:
    """Record a failed fetch of `source_id`: count it and keep `error`."""
    with connection:
        connection.execute(
            "INSERT INTO source_health (source_id, consecutive_failures, last_error)"
            " VALUES (?, 1, ?)"
            " ON CONFLICT (source_id) DO UPDATE SET"
            " consecutive_failures = consecutive_failures + 1,"
            " last_error = excluded.last_error",
            (source_id, error),
        )


def results_for[R: Assessment | Summary](
    connection: sqlite3.Connection,
    result_type: type[R],
    article_ids: Collection[str],
    model: str,
    prompt_version: str,
) -> dict[str, R]:
    """The stored results of `article_ids` by `model` with `prompt_version`, by article id."""
    columns = ", ".join(field.name for field in fields(result_type))
    rows: list[tuple[Any, ...]] = connection.execute(
        f"SELECT article_id, {columns} FROM {_RESULT_TABLES[result_type]}"
        " WHERE model = ? AND prompt_version = ?"
        " AND article_id IN (SELECT value FROM json_each(?))",
        (model, prompt_version, json.dumps(list(article_ids))),
    ).fetchall()
    return {article_id: result_type(*values) for article_id, *values in rows}


def store_results[R: Assessment | Summary](
    connection: sqlite3.Connection,
    result_type: type[R],
    results: Mapping[str, R],
    model: str,
    prompt_version: str,
    now: datetime,
) -> None:
    """Store `results`, by article id, replacing any by the same model and prompt version."""
    columns = ["article_id", "model", "prompt_version"]
    columns += [field.name for field in fields(result_type)] + ["created_at"]
    rows: list[tuple[Any, ...]] = [
        (article_id, model, prompt_version, *astuple(result), now.isoformat())
        for article_id, result in results.items()
    ]
    with connection:
        connection.executemany(
            f"INSERT OR REPLACE INTO {_RESULT_TABLES[result_type]}"
            f" ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
            rows,
        )


def failing_sources(connection: sqlite3.Connection) -> list[SourceFailure]:
    """The sources whose latest fetch failed, by id."""
    rows: list[tuple[str, int, str | None, str]] = connection.execute(
        "SELECT source_id, consecutive_failures, last_success_at, last_error"
        " FROM source_health WHERE consecutive_failures > 0 ORDER BY source_id"
    ).fetchall()
    return [
        SourceFailure(
            source_id,
            failures,
            datetime.fromisoformat(last_success) if last_success else None,
            last_error,
        )
        for source_id, failures, last_success, last_error in rows
    ]


def record_digest(
    connection: sqlite3.Connection,
    window_start: datetime,
    window_end: datetime,
    html_path: Path,
    item_article_ids: Sequence[Sequence[str]],
    sent_at: datetime,
) -> int:
    """Store a delivered digest and its items in order; returns its id.

    Each item is its article ids; a rollup's articles share the item's position.
    """
    with connection:
        row: tuple[int] = connection.execute(
            "INSERT INTO digests (window_start, window_end, created_at, html_path, sent_at)"
            " VALUES (?, ?, ?, ?, ?) RETURNING id",
            (
                window_start.astimezone(UTC).isoformat(),
                window_end.astimezone(UTC).isoformat(),
                sent_at.isoformat(),
                html_path.as_posix(),
                sent_at.isoformat(),
            ),
        ).fetchone()
        digest_id = row[0]
        connection.executemany(
            "INSERT INTO digest_items (digest_id, article_id, position) VALUES (?, ?, ?)",
            (
                (digest_id, article_id, position)
                for position, article_ids in enumerate(item_article_ids, start=1)
                for article_id in article_ids
            ),
        )
    return digest_id


def last_digest_end(connection: sqlite3.Connection) -> datetime | None:
    """Where the latest delivered digest's window ended; None if no digest was delivered yet."""
    row: tuple[str | None] = connection.execute(
        "SELECT max(window_end) FROM digests WHERE sent_at IS NOT NULL"
    ).fetchone()
    return datetime.fromisoformat(row[0]) if row[0] else None


def take_run_lock(connection: sqlite3.Connection, now: datetime) -> str | None:
    """Take the run lock, unless another run took it less than RUN_LOCK_STALE_AFTER ago.

    Returns the token that releases it, or None if another run holds it.
    """
    token = secrets.token_hex(8)
    with connection:
        # One statement, so two runs can't both find the lock free.
        cursor = connection.execute(
            "INSERT INTO run_lock (id, token, locked_at) VALUES (1, ?, ?)"
            " ON CONFLICT (id) DO UPDATE SET token = excluded.token,"
            " locked_at = excluded.locked_at WHERE run_lock.locked_at < ?",
            (
                token,
                now.astimezone(UTC).isoformat(),
                (now - RUN_LOCK_STALE_AFTER).astimezone(UTC).isoformat(),
            ),
        )
    return token if cursor.rowcount == 1 else None


def release_run_lock(connection: sqlite3.Connection, token: str) -> None:
    """Release the run lock if `token` still holds it."""
    with connection:
        connection.execute("DELETE FROM run_lock WHERE token = ?", (token,))


def start_run(connection: sqlite3.Connection, command: str, now: datetime) -> int:
    """Add a row to `runs` for `command` starting at `now`; returns its id."""
    with connection:
        row: tuple[int] = connection.execute(
            "INSERT INTO runs (command, started_at) VALUES (?, ?) RETURNING id",
            (command, now.isoformat()),
        ).fetchone()
    return row[0]


def finish_run(
    connection: sqlite3.Connection,
    run_id: int,
    stats: RunStats,
    now: datetime,
    error: str | None,
) -> None:
    """Complete run `run_id`'s row with what it did, when it finished and its error, if any."""
    columns = [field.name for field in fields(stats)] + ["finished_at", "error"]
    with connection:
        connection.execute(
            f"UPDATE runs SET {', '.join(f'{column} = ?' for column in columns)}"
            " WHERE id = ?",
            (*astuple(stats), now.isoformat(), error, run_id),
        )
