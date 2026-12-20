from contextlib import closing
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest
from fake_api import FakeAPI, api_error, rate_every_article, summary
from pydantic import SecretStr

from engineering_digest import cli, llm
from engineering_digest.cli import main
from engineering_digest.collect import SourceResult, collect
from engineering_digest.settings import LLMConfig, load_settings
from engineering_digest.storage import (
    Article,
    open_database,
    record_digest,
    store_articles,
    take_run_lock,
)


def store(root: Path, *titles: str) -> None:
    """Store an article from Simon Willison's Weblog (credibility 5) for each title, an hour old."""
    now = datetime.now(UTC)
    with closing(open_database(root)) as connection:
        store_articles(
            connection,
            [
                Article(
                    source_id="simon-willison",
                    title=title,
                    url=f"https://example.com/{number}",
                    published_at=now - timedelta(hours=1),
                    fetched_at=now,
                    snippet="Some text.",
                )
                for number, title in enumerate(titles)
            ],
        )


def with_key(root: Path) -> None:
    (root / ".env").write_text("ANTHROPIC_API_KEY=test-key\n", encoding="utf-8")


def use(api: FakeAPI, monkeypatch: pytest.MonkeyPatch) -> FakeAPI:
    """Make the command's LLM requests go to `api`."""

    connect = llm.connect

    def connect_to_fake(key: SecretStr | None, config: LLMConfig) -> llm.LLM:
        return connect(key, config, api.http_client())

    monkeypatch.setattr(llm, "connect", connect_to_fake)
    return api


def test_init_creates_the_database_and_copies_the_example_files(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["init"], root)

    assert (root / "data" / "digest.db").is_file()
    for example, target in (
        ("config/local.example.yaml", "config/local.yaml"),
        (".env.example", ".env"),
    ):
        assert (root / target).read_bytes() == (root / example).read_bytes()
    assert "Created .env from .env.example" in capsys.readouterr().out


def test_init_keeps_existing_local_files(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / ".env").write_text("ANTHROPIC_API_KEY=test-value\n", encoding="utf-8")

    main(["init"], root)

    assert (root / ".env").read_text(
        encoding="utf-8"
    ) == "ANTHROPIC_API_KEY=test-value\n"
    assert "Kept the existing .env" in capsys.readouterr().out


def test_without_a_key_the_digest_is_ranked_by_keywords_and_says_so(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store(root, "Claude Code agents ship")

    main(["digest"], root)

    [path] = (root / "data" / "digests").glob("*.html")
    html = path.read_text(encoding="utf-8")
    assert "Claude Code agents ship" in html
    assert "Ranked by keywords. LLM cost this run: $0.00." in html
    assert capsys.readouterr().out == (
        "LLM skipped: there's no ANTHROPIC_API_KEY in .env. Articles without an"
        " assessment are ranked by keywords, and items without a summary show their"
        " feed text.\n"
        f"Wrote data/digests/{path.name}: 1 items from 1 considered\n"
    )


def test_no_llm_sends_no_request_even_with_a_key(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with_key(root)
    api = use(FakeAPI(), monkeypatch)
    store(root, "Claude Code agents ship")

    main(["digest", "--no-llm"], root)

    assert api.requests == []
    output = capsys.readouterr().out
    assert output.startswith("LLM skipped: --no-llm was given.")
    assert "1 items from 1 considered" in output


def test_dry_run_sends_sorting_requests_only_and_writes_no_file(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with_key(root)
    api = use(FakeAPI(rate_every_article("ai-coding-tools")), monkeypatch)
    store(root, "Quarterly notes", "A second post")
    min_score = load_settings(root).preferences.scoring.min_score

    main(["digest", "--dry-run"], root)

    assert [body["model"] for body in api.requests] == ["claude-haiku-5-5"]
    assert not (root / "data" / "digests").exists()
    assert capsys.readouterr().out.splitlines() == [
        (
            "Sorting with claude-haiku-5-5: 1 sent, 1 answered, 0 failed,"
            " 0 from the cache; 1,000 input and 100 output tokens; $0.0001"
        ),
        (
            f"Dry run: 2 items clear min_score {min_score} from 2 considered. No summaries"
            " were requested and no file was written."
        ),
    ]


def test_a_digest_prints_one_line_per_stage(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with_key(root)
    use(FakeAPI(rate_every_article("ai-coding-tools"), summary()), monkeypatch)
    store(root, "Quarterly notes")

    main(["digest"], root)

    [path] = (root / "data" / "digests").glob("*.html")
    assert capsys.readouterr().out.splitlines() == [
        (
            "Sorting with claude-haiku-5-5: 1 sent, 1 answered, 0 failed,"
            " 0 from the cache; 1,000 input and 100 output tokens; $0.0001"
        ),
        (
            "Summaries with claude-opus-5-5: 1 sent, 1 answered, 0 failed,"
            " 0 from the cache; 1,000 input and 100 output tokens; $0.0060"
        ),
        f"Wrote data/digests/{path.name}: 1 items from 1 considered",
    ]
    assert (
        "Ranked with claude-haiku-5-5, summarized with claude-opus-5-5."
        " LLM cost this run: $0.0062." in path.read_text(encoding="utf-8")
    )


def test_an_api_error_says_the_llm_stopped_and_still_writes_the_digest(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with_key(root)
    use(FakeAPI(api_error(401, "invalid x-api-key")), monkeypatch)
    store(root, "Claude Code agents ship")

    main(["digest"], root)

    output = capsys.readouterr().out
    assert "LLM stopped: the API answered 401" in output
    assert "1 items from 1 considered" in output


def test_a_config_error_exits_1_naming_the_file(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "config/sources.yaml").write_text("sources: 3\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        main(["digest"], root)

    assert exit_info.value.code == 1
    assert capsys.readouterr().err.startswith("config/sources.yaml: ")


def serve(monkeypatch: pytest.MonkeyPatch, status: int) -> list[httpx.Request]:
    """Answer every feed request `collect` sends with `status`; returns the requests."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status)

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(cli, "collect", partial(collect, transport=transport))
    return requests


def runs(root: Path) -> list[tuple[Any, ...]]:
    """Each run's command, counts, cost and error, oldest first; asserts each has finished."""
    with closing(open_database(root)) as connection:
        rows: list[tuple[Any, ...]] = connection.execute(
            "SELECT command, new_articles, failed_sources, considered, selected,"
            " digest_id, llm_requests, input_tokens, output_tokens, estimated_cost,"
            " error, finished_at IS NOT NULL FROM runs ORDER BY id"
        ).fetchall()
    assert all(row[-1] for row in rows)
    return [row[:-1] for row in rows]


def digest_ended(root: Path, age: timedelta) -> None:
    """Record a delivered digest whose window ended `age` ago."""
    end = datetime.now(UTC) - age
    with closing(open_database(root)) as connection:
        record_digest(connection, end - timedelta(days=7), end, Path("x.html"), [], end)


def test_run_collects_writes_the_digest_and_records_the_run(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with_key(root)
    use(FakeAPI(rate_every_article("ai-coding-tools"), summary()), monkeypatch)
    feeds = serve(monkeypatch, 304)
    store(root, "Quarterly notes")

    main(["run"], root)

    enabled = [source for source in load_settings(root).sources if source.enabled]
    assert len(feeds) == len(enabled)
    output = capsys.readouterr().out.splitlines()
    assert output[0] == f"{enabled[0].name}: 0 new"
    assert output[-1].startswith("Wrote data/digests/")
    [(*counts, cost, error)] = runs(root)
    assert counts == ["run", 0, 0, 1, 1, 1, 2, 2000, 200]
    # 1,000 and 100 tokens each at Haiku's and Opus's prices.
    assert cost == pytest.approx((100 + 50 + 4000 + 2000) / 1_000_000)
    assert error is None


def test_a_second_run_in_the_same_week_collects_but_writes_no_digest(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, 304)
    store(root, "Claude Code agents ship")
    main(["run"], root)
    capsys.readouterr()

    main(["run"], root)

    output = capsys.readouterr().out
    assert "No digest is due until " in output and "Wrote" not in output
    assert len(list((root / "data" / "digests").glob("*.html"))) == 1
    assert [row[:6] for row in runs(root)] == [
        ("run", 0, 0, 1, 1, 1),
        ("run", 0, 0, None, None, None),
    ]


def test_digest_waits_until_due_unless_forced(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store(root, "Claude Code agents ship")
    digest_ended(root, timedelta(days=3))

    main(["digest"], root)

    assert "No digest is due until " in capsys.readouterr().out
    assert not (root / "data" / "digests").exists()
    main(["digest", "--force"], root)
    assert "Wrote data/digests/" in capsys.readouterr().out


def test_digest_covers_the_articles_since_the_last_digest(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store(root, "Claude Code agents ship")  # An hour old.
    digest_ended(root, timedelta(minutes=30))

    main(["digest", "--force"], root)

    assert capsys.readouterr().out.endswith(": 0 items from 0 considered\n")


def test_a_run_while_the_lock_is_held_exits_without_doing_anything(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    feeds = serve(monkeypatch, 304)
    with closing(open_database(root)) as connection:
        take_run_lock(connection, datetime.now(UTC) - timedelta(hours=1))

    with pytest.raises(SystemExit) as exit_info:
        main(["run"], root)

    assert exit_info.value.code == 1
    assert capsys.readouterr().err.startswith("Another run is in progress")
    assert feeds == [] and runs(root) == []


def test_a_lock_left_by_a_crashed_run_does_not_block_later_runs(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    feeds = serve(monkeypatch, 304)
    with closing(open_database(root)) as connection:
        take_run_lock(connection, datetime.now(UTC) - timedelta(hours=7))

    main(["run"], root)

    assert feeds and len(runs(root)) == 1


def test_an_error_is_recorded_with_the_run_and_releases_the_lock(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_collect(*_arguments: object) -> list[SourceResult]:
        raise RuntimeError("disk full")

    monkeypatch.setattr(cli, "collect", broken_collect)

    with pytest.raises(RuntimeError, match="disk full"):
        main(["run"], root)

    [row] = runs(root)
    assert row[-1] == "RuntimeError: disk full"
    serve(monkeypatch, 304)
    main(["collect"], root)
    assert [row[0] for row in runs(root)] == ["run", "collect"]


def test_failing_sources_are_counted_in_the_run(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    feeds = serve(monkeypatch, 500)

    main(["collect"], root)

    assert runs(root) == [
        ("collect", 0, len(feeds), None, None, None, None, None, None, None, None)
    ]
