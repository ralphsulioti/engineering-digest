"""The engineering-digest command."""

import argparse
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime

from engineering_digest.collect import SourceResult, collect
from engineering_digest.settings import ConfigError, Settings, load_settings
from engineering_digest.storage import open_database


def main() -> None:
    """Run the subcommand given on the command line."""
    parser = argparse.ArgumentParser(
        prog="engineering-digest",
        description="Collect engineering news from RSS and Atom feeds.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "collect", help="fetch every enabled source and store its new articles"
    ).set_defaults(handler=_collect)
    arguments = parser.parse_args()
    handler: Callable[[Settings], None] = arguments.handler

    try:
        settings = load_settings()
    except ConfigError as error:
        parser.exit(1, f"{error}\n")

    handler(settings)


def _collect(settings: Settings) -> None:
    with closing(open_database()) as connection:
        results: list[SourceResult] = collect(
            settings.sources, connection, datetime.now(UTC)
        )
    for result in results:
        outcome = (
            f"failed: {result.error}" if result.error else f"{result.new_articles} new"
        )
        print(f"{result.source.name}: {outcome}")
