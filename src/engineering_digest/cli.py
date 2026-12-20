"""The engineering-digest command."""

import argparse
import shutil
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from engineering_digest.collect import SourceResult, collect
from engineering_digest.schedule import digest_window, is_due, next_digest_day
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
from engineering_digest.storage import (
    DATABASE_FILE,
    RUN_LOCK_STALE_AFTER,
    RunStats,
    finish_run,
    last_digest_end,
    open_database,
    record_digest,
    release_run_lock,
    start_run,
    take_run_lock,
)

if TYPE_CHECKING:
    from engineering_digest.llm import LLMReport, StageUsage

type Handler = Callable[[Settings, Path, argparse.Namespace], None]


@dataclass(frozen=True)
class Run:
    """A command holding the run lock: its database connection, its start, and what it did so far."""

    connection: sqlite3.Connection
    started_at: datetime
    stats: RunStats


type Command = Callable[[Settings, Path, argparse.Namespace, Run], None]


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
    ).set_defaults(handler=_recorded(_collect))
    digest = commands.add_parser(
        "digest",
        help="write the HTML digest if one is due, covering the articles since the last one",
    )
    digest.add_argument(
        "--force", action="store_true", help="write a digest even if none is due"
    )
    digest.add_argument(
        "--no-llm",
        action="store_true",
        help="send no LLM requests; assessments and summaries stored by earlier runs are still used",
    )
    digest.add_argument(
        "--dry-run",
        action="store_true",
        help="run the sorting pass on the window a digest would cover now, and say how many"
        " items clear min_score, without summaries, a file, or waiting until one is due",
    )
    digest.set_defaults(handler=_recorded(_digest))
    commands.add_parser(
        "run",
        help="collect, then write the digest if one is due (what the daily schedule runs)",
    ).set_defaults(handler=_recorded(_run), force=False, no_llm=False, dry_run=False)
    parsed = parser.parse_args(arguments)
    handler: Handler = parsed.handler

    try:
        settings = load_settings(root)
    except ConfigError as error:
        parser.exit(1, f"{error}\n")

    handler(settings, root, parsed)


def _recorded(command: Command) -> Handler:
    """`command` as a handler that holds the run lock while it runs, and records it in `runs`.

    If another run holds the lock, it exits with status 1 without doing anything.
    """

    def handler(settings: Settings, root: Path, arguments: argparse.Namespace) -> None:
        started_at = datetime.now(UTC)
        with closing(open_database(root)) as connection:
            token = take_run_lock(connection, started_at)
            if token is None:
                hours = RUN_LOCK_STALE_AFTER.total_seconds() / 3600
                print(
                    "Another run is in progress, so nothing was done. A run lock older"
                    f" than {hours:g} hours is taken to be left by a crashed run, and ignored.",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            run = Run(connection, started_at, RunStats())
            run_id = start_run(connection, arguments.command, started_at)
            error: str | None = None
            try:
                command(settings, root, arguments, run)
            except BaseException as exception:
                # Recorded in the run's row, then raised as before.
                error = f"{type(exception).__name__}: {exception}"
                raise
            finally:
                finish_run(connection, run_id, run.stats, datetime.now(UTC), error)
                release_run_lock(connection, token)

    return handler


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


def _collect(
    settings: Settings, _root: Path, _arguments: argparse.Namespace, run: Run
) -> None:
    results: list[SourceResult] = collect(
        settings.sources, run.connection, run.started_at
    )
    run.stats.new_articles = sum(result.new_articles for result in results)
    run.stats.failed_sources = sum(1 for result in results if result.error)
    for result in results:
        outcome = (
            f"failed: {result.error}" if result.error else f"{result.new_articles} new"
        )
        print(f"{result.source.name}: {outcome}")


def _digest(
    settings: Settings, root: Path, arguments: argparse.Namespace, run: Run
) -> None:
    interval_days = settings.preferences.digest_interval_days
    last_end = last_digest_end(run.connection)
    skips_due_check = arguments.force or arguments.dry_run
    # is_due is always true before the first digest, when last_end is None.
    if last_end and not (
        skips_due_check or is_due(last_end, run.started_at, interval_days)
    ):
        due = next_digest_day(last_end, interval_days)
        ended = last_end.astimezone()
        print(
            f"No digest is due until {due:%b} {due.day}; the last one covered up to"
            f" {ended:%b} {ended.day}. digest --force writes one now."
        )
        return

    # Importing the Anthropic SDK takes seconds, so only a digest does it.
    from engineering_digest.digest import write_digest
    from engineering_digest.llm import LLM, connect, offline
    from engineering_digest.pipeline import build_digest, select_items

    config = settings.preferences.llm
    llm: LLM = (
        offline(config, "--no-llm was given")
        if arguments.no_llm
        else connect(settings.anthropic_api_key, config)
    )
    start, end = digest_window(last_end, run.started_at, interval_days)
    if arguments.dry_run:
        selection = select_items(run.connection, settings, llm, start, end)
        _record_llm(run.stats, llm.report())
        run.stats.considered = selection.considered
        run.stats.selected = len(selection.items)
        _print_llm_report(llm.report())
        print(
            f"Dry run: {len(selection.items)} items clear min_score"
            f" {settings.preferences.scoring.min_score} from {selection.considered}"
            " considered. No summaries were requested and no file was written."
        )
        return

    digest = build_digest(run.connection, settings, llm, start, end)
    _record_llm(run.stats, digest.llm)
    run.stats.considered = digest.considered
    run.stats.selected = digest.selected
    path = write_digest(digest, root)
    # Until email is set up, writing the file is delivering the digest.
    run.stats.digest_id = record_digest(
        run.connection,
        start,
        end,
        path.relative_to(root),
        [tuple(article.id for article in item.articles) for item in digest.items],
        datetime.now(UTC),
    )
    _print_llm_report(digest.llm)
    print(
        f"Wrote {path.relative_to(root).as_posix()}: {digest.selected} items"
        f" from {digest.considered} considered"
    )


def _run(
    settings: Settings, root: Path, arguments: argparse.Namespace, run: Run
) -> None:
    _collect(settings, root, arguments, run)
    _digest(settings, root, arguments, run)


def _record_llm(stats: RunStats, report: LLMReport) -> None:
    stats.llm_requests = report.sorting.requests + report.summaries.requests
    stats.input_tokens = report.sorting.input_tokens + report.summaries.input_tokens
    stats.output_tokens = report.sorting.output_tokens + report.summaries.output_tokens
    stats.estimated_cost = report.cost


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
