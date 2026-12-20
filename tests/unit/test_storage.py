from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from engineering_digest.storage import Article, open_database, store_articles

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
