"""The engineering-digest command."""

import argparse
import shutil
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from engineering_digest.collect import SourceResult, collect
from engineering_digest.digest import build_digest, write_digest
from engineering_digest.settings import (
    ENV_EXAMPLE_FILE,
    ENV_FILE,
    LOCAL_EXAMPLE_FILE,
    LOCAL_FILE,
    PROJECT_ROOT,
    ConfigError,
    Settings,
    load_settings,
)
from engineering_digest.storage import DATABASE_FILE, open_database

type Handler = Callable[[Settings, Path], None]


def main(arguments: list[str] | None = None, root: Path = PROJECT_ROOT) -> None:
    """Run the subcommand in `arguments` (the command line by default) on the project at `root`."""
    parser = argparse.ArgumentParser(
        prog="engineering-digest",
        description="Collect engineering news from RSS and Atom feeds and write a digest.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "init", help="create the database, and config/local.yaml and .env if missing"
    ).set_defaults(handler=_init)
    commands.add_parser(
        "collect", help="fetch every enabled source and store its new articles"
    ).set_defaults(handler=_collect)
    commands.add_parser(
        "digest", help="write the HTML digest of the last digest_interval_days"
    ).set_defaults(handler=_digest)
    parsed = parser.parse_args(arguments)
    handler: Handler = parsed.handler

    try:
        settings = load_settings(root)
    except ConfigError as error:
        parser.exit(1, f"{error}\n")

    handler(settings, root)


def _init(settings: Settings, root: Path) -> None:
    open_database(root).close()
    print(f"Database: {DATABASE_FILE.as_posix()}")
    for example, target in (
        (LOCAL_EXAMPLE_FILE, LOCAL_FILE),
        (ENV_EXAMPLE_FILE, ENV_FILE),
    ):
        if (root / target).exists():
            print(f"Kept the existing {target.as_posix()}")
        else:
            shutil.copyfile(root / example, root / target)
            print(f"Created {target.as_posix()} from {example.as_posix()}")


def _collect(settings: Settings, root: Path) -> None:
    with closing(open_database(root)) as connection:
        results: list[SourceResult] = collect(
            settings.sources, connection, datetime.now(UTC)
        )
    for result in results:
        outcome = (
            f"failed: {result.error}" if result.error else f"{result.new_articles} new"
        )
        print(f"{result.source.name}: {outcome}")


def _digest(settings: Settings, root: Path) -> None:
    with closing(open_database(root)) as connection:
        digest = build_digest(connection, settings, datetime.now(UTC))
    path = write_digest(digest, root)
    print(
        f"Wrote {path.relative_to(root).as_posix()}: {digest.selected} items"
        f" from {digest.considered} considered"
    )
