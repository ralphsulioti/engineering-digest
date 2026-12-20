import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from factories import NOW

from engineering_digest.storage import (
    RUN_LOCK_STALE_AFTER,
    Article,
    FeedValidators,
    SourceFailure,
    failing_sources,
    last_digest_end,
    open_database,
    record_digest,
    record_failure,
    record_success,
    release_run_lock,
    store_articles,
    take_run_lock,
)

ARTICLE = Article(
    source_id="example",
    title="Example",
    url="https://example.com/story?utm_source=feed",
    published_at=datetime(2026, 10, 29, 10, 0, tzinfo=UTC),
    fetched_at=datetime(2026, 10, 29, 11, 0, tzinfo=UTC),
    snippet="",
)


def test_database_is_created_under_data(tmp_path: Path) -> None:
    open_database(tmp_path).close()

    assert (tmp_path / "data" / "digest.db").is_file()


def test_storing_an_article_again_keeps_one_row(tmp_path: Path) -> None:
    with closing(open_database(tmp_path)) as connection:
        assert store_articles(connection, [ARTICLE]) == 1

    # A later run opens the database again.
    with closing(open_database(tmp_path)) as connection:
        assert store_articles(connection, [ARTICLE]) == 0
        assert connection.execute("SELECT count(*) FROM articles").fetchone() == (1,)


def test_a_held_run_lock_is_not_taken_again_until_released(
    connection: sqlite3.Connection,
) -> None:
    token = take_run_lock(connection, NOW)

    assert token is not None
    assert take_run_lock(connection, NOW + timedelta(hours=1)) is None
    release_run_lock(connection, token)
    assert take_run_lock(connection, NOW + timedelta(hours=1)) is not None


def test_a_lock_left_by_a_crashed_run_is_taken_once_stale(
    connection: sqlite3.Connection,
) -> None:
    crashed = take_run_lock(connection, NOW)

    assert take_run_lock(connection, NOW + RUN_LOCK_STALE_AFTER) is None
    later = take_run_lock(connection, NOW + RUN_LOCK_STALE_AFTER + timedelta(minutes=1))
    assert later is not None
    # The crashed run's token no longer releases the lock the later run holds.
    assert crashed is not None
    release_run_lock(connection, crashed)
    assert take_run_lock(connection, NOW + RUN_LOCK_STALE_AFTER * 1.5) is None


def test_the_last_digest_end_is_the_latest_delivered_window_end(
    connection: sqlite3.Connection,
) -> None:
    assert last_digest_end(connection) is None
    store_articles(connection, [ARTICLE])

    for end in (NOW - timedelta(days=7), NOW):
        record_digest(connection, end - timedelta(days=7), end, Path("x.html"), [], end)
    record_digest(
        connection,
        NOW - timedelta(days=7),
        NOW,
        Path("y.html"),
        [(ARTICLE.id,)],
        NOW,
    )

    assert last_digest_end(connection) == NOW
    assert connection.execute(
        "SELECT digest_id, article_id, position FROM digest_items"
    ).fetchall() == [(3, ARTICLE.id, 1)]


def test_failing_sources_lists_only_sources_whose_last_fetch_failed(
    connection: sqlite3.Connection,
) -> None:
    record_success(connection, "steady", FeedValidators(), NOW)
    record_success(connection, "broken", FeedValidators(), NOW - timedelta(days=2))
    for _ in range(2):
        record_failure(connection, "broken", "HTTP 503")

    assert failing_sources(connection) == [
        SourceFailure("broken", 2, NOW - timedelta(days=2), "HTTP 503")
    ]
