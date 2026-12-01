from pathlib import Path

import pytest

from engineering_digest.cli import main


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


def test_digest_writes_the_html_file_and_says_where(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["digest"], root)

    [path] = (root / "data" / "digests").glob("*.html")
    assert "A quiet week" in path.read_text(encoding="utf-8")
    assert capsys.readouterr().out == (
        f"Wrote data/digests/{path.name}: 0 items from 0 considered\n"
    )


def test_a_config_error_exits_1_naming_the_file(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "config/sources.yaml").write_text("sources: 3\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        main(["digest"], root)

    assert exit_info.value.code == 1
    assert capsys.readouterr().err.startswith("config/sources.yaml: ")
