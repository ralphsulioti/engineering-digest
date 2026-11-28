import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from pydantic import HttpUrl

from engineering_digest.collect import SourceResult, collect
from engineering_digest.settings import Source
from engineering_digest.storage import open_database

type Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def connection(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(open_database(tmp_path)) as connection:
        yield connection


def source(source_id: str) -> Source:
    """A source whose feed is served from the host `<source_id>.example.com`."""
    return Source(
        id=source_id,
        name=source_id.title(),
        url=HttpUrl(f"https://{source_id}.example.com/feed.xml"),
        kind="primary",
        credibility=3,
    )


def entry(slug: str, link: str | None = None) -> str:
    link = f"https://example.com/{slug}" if link is None else link
    return f'<entry><title>{slug}</title><link href="{link}"/></entry>'


def atom(*entries: str) -> bytes:
    """An Atom feed holding `entries`."""
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom"><title>Example</title>'
        + "".join(entries)
        + "</feed>"
    ).encode()


def ok_response(
    content: bytes, headers: dict[str, str] | None = None
) -> httpx.Response:
    """A 200 response with `content`, served as Atom unless `headers` sets the content type."""
    return httpx.Response(
        200,
        headers={"content-type": "application/atom+xml", **(headers or {})},
        content=content,
    )


def serving(content: bytes, headers: dict[str, str] | None = None) -> Handler:
    """A handler that answers every request with `ok_response(content, headers)`."""
    return lambda request: ok_response(content, headers)


def run(
    connection: sqlite3.Connection, sources: list[Source], handler: Handler
) -> list[SourceResult]:
    return collect(sources, connection, datetime.now(UTC), httpx.MockTransport(handler))


def outcomes(results: list[SourceResult]) -> list[tuple[int, str | None]]:
    return [(result.new_articles, result.error) for result in results]


def health(connection: sqlite3.Connection, source_id: str) -> tuple[int, str | None]:
    """The source's consecutive failures and last error."""
    row: tuple[int, str | None] = connection.execute(
        "SELECT consecutive_failures, last_error FROM source_health WHERE source_id = ?",
        (source_id,),
    ).fetchone()
    return row


def test_collecting_again_adds_nothing_new(connection: sqlite3.Connection) -> None:
    handler = serving(atom(entry("first"), entry("second")))

    assert outcomes(run(connection, [source("blog")], handler)) == [(2, None)]
    assert outcomes(run(connection, [source("blog")], handler)) == [(0, None)]


def test_malformed_entries_are_skipped_and_the_rest_stored(
    connection: sqlite3.Connection,
) -> None:
    feed = atom(
        "<entry><title>No link</title></entry>",
        '<entry><link href="https://example.com/no-title"/></entry>',
        entry("script", link="javascript:alert(1)"),
        entry("kept"),
    )

    assert outcomes(run(connection, [source("blog")], serving(feed))) == [(1, None)]


def test_failing_sources_are_recorded_and_the_others_still_collected(
    connection: sqlite3.Connection,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "down.example.com":
            return httpx.Response(500)
        if request.url.host == "offline.example.com":
            raise httpx.ConnectError("Connection refused", request=request)
        return ok_response(atom(entry("story")))

    results = run(
        connection, [source("down"), source("offline"), source("blog")], handler
    )

    assert outcomes(results) == [
        (0, "HTTP 500"),
        (0, "ConnectError: Connection refused"),
        (1, None),
    ]
    assert health(connection, "down") == (1, "HTTP 500")
    assert health(connection, "offline") == (1, "ConnectError: Connection refused")


def test_a_source_that_recovers_has_its_failures_cleared(
    connection: sqlite3.Connection,
) -> None:
    blog = [source("blog")]
    for _ in range(2):
        run(connection, blog, lambda request: httpx.Response(503))
    assert health(connection, "blog") == (2, "HTTP 503")

    run(connection, blog, serving(atom()))

    assert health(connection, "blog") == (0, None)


def test_an_unchanged_feed_is_a_success_with_nothing_new(
    connection: sqlite3.Connection,
) -> None:
    etag, last_modified = '"v1"', "Thu, 19 Nov 2026 12:00:00 GMT"
    sent: list[tuple[str | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(
            (
                request.headers.get("if-none-match"),
                request.headers.get("if-modified-since"),
            )
        )
        if request.headers.get("if-none-match") == etag:
            return httpx.Response(304)
        return ok_response(
            atom(entry("story")), {"etag": etag, "last-modified": last_modified}
        )

    results = [run(connection, [source("blog")], handler)[0] for _ in range(3)]

    assert outcomes(results) == [(1, None), (0, None), (0, None)]
    # The third request shows the validators survive a 304, which doesn't repeat them.
    assert sent == [(None, None), (etag, last_modified), (etag, last_modified)]
    assert health(connection, "blog") == (0, None)


def test_a_feed_with_a_parse_warning_is_still_collected(
    connection: sqlite3.Connection,
) -> None:
    # Like Python Insider, which serves its feed as application/octet-stream.
    handler = serving(
        atom(entry("story")), {"content-type": "application/octet-stream"}
    )

    assert outcomes(run(connection, [source("blog")], handler)) == [(1, None)]


def test_a_page_that_is_not_a_feed_is_recorded_as_failing(
    connection: sqlite3.Connection,
) -> None:
    handler = serving(
        b"<!doctype html><html><body><p>We've moved</p></body></html>",
        {"content-type": "text/html"},
    )

    assert outcomes(run(connection, [source("blog")], handler)) == [(0, "Not a feed")]
    assert health(connection, "blog") == (1, "Not a feed")


def test_a_body_naming_a_local_file_is_not_read(
    connection: sqlite3.Connection, tmp_path: Path
) -> None:
    local_feed = tmp_path / "feed.xml"
    local_feed.write_bytes(atom(entry("from-disk")))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=str(local_feed).encode())

    assert outcomes(run(connection, [source("blog")], handler)) == [(0, "Not a feed")]
