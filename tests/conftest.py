import shutil
import socket
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from engineering_digest.settings import (
    ENV_EXAMPLE_FILE,
    LOCAL_EXAMPLE_FILE,
    PREFERENCES_FILE,
    PROJECT_ROOT,
    SOURCES_FILE,
    LLMConfig,
    LLMStage,
    Preferences,
    ScoreWeights,
    Scoring,
    Topic,
)
from engineering_digest.storage import open_database

# Round made-up prices, so costs in tests are easy to work out by hand.
LLM_CONFIG = LLMConfig(
    max_cost_per_run=2.0,
    sorting=LLMStage(
        model="sorting-model",
        effort="low",
        max_tokens=1000,
        input_price=1.0,
        output_price=10.0,
    ),
    summaries=LLMStage(
        model="summaries-model",
        effort="medium",
        max_tokens=2000,
        input_price=10.0,
        output_price=100.0,
    ),
)


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that opens a network connection."""

    def refuse(_socket: socket.socket, address: object) -> None:
        # pytest.fail raises a BaseException, which code handling network errors won't catch.
        pytest.fail(f"Tests can't use the network (tried to connect to {address})")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


@pytest.fixture(autouse=True)
def no_api_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a real ANTHROPIC_API_KEY in the environment out of the tests."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project root holding copies of the committed config and example files."""
    for file in (SOURCES_FILE, PREFERENCES_FILE, LOCAL_EXAMPLE_FILE, ENV_EXAMPLE_FILE):
        (tmp_path / file).parent.mkdir(exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / file, tmp_path / file)
    return tmp_path


@pytest.fixture
def connection(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(open_database(tmp_path)) as connection:
        yield connection


@pytest.fixture
def preferences() -> Preferences:
    """Two made-up topics, one exclude keyword, and the committed scoring."""
    return Preferences(
        digest_interval_days=7,
        relevance_question="Would this help?",
        topics={
            "tools": Topic(label="Tools", keywords=("agent*", "Git", "Claude Code")),
            "models": Topic(label="Models", keywords=("Claude",)),
        },
        exclude_keywords=("webinar",),
        skip_prerelease_versions=True,
        scoring=Scoring(
            min_score=0.55, weights=ScoreWeights(relevance=0.65, credibility=0.35)
        ),
        llm=LLM_CONFIG,
    )
