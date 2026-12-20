"""Values derived from feed entries: the cleaned URL, the article id, the time in UTC and plain text."""

import hashlib
import time
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import urlsplit, urlunsplit

import feedparser

# Tags whose start or end separates words, so "<p>a</p><p>b</p>" reads "a b".
_BLOCK_TAGS = frozenset(
    {"p", "br", "div", "li", "ul", "ol", "blockquote", "pre", "tr", "td", "th"}
    | {f"h{level}" for level in range(1, 7)}
)


def clean_url(url: str) -> str:
    """Return `url` without its `utm_*` tracking parameters; every other part is kept as it is."""
    parts = urlsplit(url)
    kept: list[str] = [
        parameter
        for parameter in parts.query.split("&")
        if not parameter.lower().startswith("utm_")
    ]
    return urlunsplit(parts._replace(query="&".join(kept)))


def article_id(url: str) -> str:
    """The id of the article at `url`: the SHA-256 hex digest of its cleaned URL."""
    return hashlib.sha256(clean_url(url).encode("utf-8")).hexdigest()


def published_at(entry: feedparser.FeedParserDict) -> datetime | None:
    """When `entry` was published, or else last updated, in UTC; None if the feed gives neither."""
    # feedparser has already converted these to UTC.
    parsed: time.struct_time | None = entry.get("published_parsed") or entry.get(
        "updated_parsed"
    )
    return datetime(*parsed[:6], tzinfo=UTC) if parsed else None


def plain_text(html: str, length: int | None = None) -> str:
    """The text of `html` with whitespace collapsed, and `shorten`ed to `length` if one is given."""
    parser = _TextParser()
    parser.feed(html)
    parser.close()
    text = " ".join("".join(parser.parts).split())
    return text if length is None else shorten(text, length)


def shorten(text: str, length: int) -> str:
    """`text` if it fits in `length`; else cut at the last word that fits, plus "…".

    A single word longer than `length` is cut inside, so the result is never longer than
    `length` + 1.
    """
    if len(text) <= length:
        return text
    fits = text[: length + 1]
    return (fits.rsplit(" ", 1)[0] if " " in fits else text[:length]) + "…"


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
