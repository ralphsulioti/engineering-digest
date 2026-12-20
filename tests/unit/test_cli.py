from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fake_api import FakeAPI, api_error, rate_every_article, summary
from pydantic import SecretStr

from engineering_digest import llm
from engineering_digest.cli import main
from engineering_digest.settings import LLMConfig, load_settings
from engineering_digest.storage import Article, open_database, store_articles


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
