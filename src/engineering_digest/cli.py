"""The engineering-digest command."""

import argparse
import shutil
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from engineering_digest.collect import SourceResult, collect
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

if TYPE_CHECKING:
    from engineering_digest.llm import LLMReport, StageUsage

type Handler = Callable[[Settings, Path, argparse.Namespace], None]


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
    digest = commands.add_parser(
        "digest", help="write the HTML digest of the last digest_interval_days"
    )
    digest.add_argument(
        "--no-llm",
        action="store_true",
        help="send no LLM requests; assessments and summaries stored by earlier runs are still used",
    )
    digest.add_argument(
        "--dry-run",
        action="store_true",
        help="run the sorting pass and say how many items clear min_score, without summaries or a file",
    )
    digest.set_defaults(handler=_digest)
    parsed = parser.parse_args(arguments)
    handler: Handler = parsed.handler

    try:
        settings = load_settings(root)
    except ConfigError as error:
        parser.exit(1, f"{error}\n")

    handler(settings, root, parsed)


def _init(settings: Settings, root: Path, _arguments: argparse.Namespace) -> None:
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


def _collect(settings: Settings, root: Path, _arguments: argparse.Namespace) -> None:
    with closing(open_database(root)) as connection:
        results: list[SourceResult] = collect(
            settings.sources, connection, datetime.now(UTC)
        )
    for result in results:
        outcome = (
            f"failed: {result.error}" if result.error else f"{result.new_articles} new"
        )
        print(f"{result.source.name}: {outcome}")


def _digest(settings: Settings, root: Path, arguments: argparse.Namespace) -> None:
    # Importing the Anthropic SDK takes seconds, so only this command does it.
    from engineering_digest.digest import write_digest
    from engineering_digest.llm import LLM, connect, offline
    from engineering_digest.pipeline import build_digest, select_items

    config = settings.preferences.llm
    llm: LLM = (
        offline(config, "--no-llm was given")
        if arguments.no_llm
        else connect(settings.anthropic_api_key, config)
    )
    now = datetime.now(UTC)
    with closing(open_database(root)) as connection:
        if arguments.dry_run:
            selection = select_items(connection, settings, llm, now)
            _print_llm_report(llm.report())
            print(
                f"Dry run: {len(selection.items)} items clear min_score"
                f" {settings.preferences.scoring.min_score} from {selection.considered}"
                " considered. No summaries were requested and no file was written."
            )
            return
        digest = build_digest(connection, settings, llm, now)
    path = write_digest(digest, root)
    _print_llm_report(digest.llm)
    print(
        f"Wrote {path.relative_to(root).as_posix()}: {digest.selected} items"
        f" from {digest.considered} considered"
    )


def _print_llm_report(report: LLMReport) -> None:
    """One line per stage that did anything, then the report's stop note, if it has one."""
    from engineering_digest.llm import dollars

    stages: tuple[tuple[str, str, StageUsage], ...] = (
        ("Sorting", report.config.sorting.model, report.sorting),
        ("Summaries", report.config.summaries.model, report.summaries),
    )
    for name, model, usage in stages:
        if usage.requests or usage.cached:
            print(
                f"{name} with {model}: {usage.requests} sent, {usage.answered} answered,"
                f" {usage.failed} failed, {usage.cached} from the cache;"
                f" {usage.input_tokens:,} input and {usage.output_tokens:,} output"
                f" tokens; {dollars(usage.cost)}"
            )
    if report.stop_note:
        print(report.stop_note)
