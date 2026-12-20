from datetime import timedelta

import pytest
from factories import NOW, WEEK_BEFORE_NOW

from engineering_digest.schedule import digest_window, is_due

WEEK = 7


def test_the_first_digest_is_due_and_covers_the_last_interval() -> None:
    assert is_due(None, NOW, WEEK)
    assert digest_window(None, NOW, WEEK) == (WEEK_BEFORE_NOW, NOW)


@pytest.mark.parametrize(
    ("age", "due"),
    [
        (timedelta(days=3), False),
        (timedelta(days=6), False),
        (timedelta(days=7), True),
        # The daily run started a minute earlier than last week's.
        (timedelta(days=7) - timedelta(minutes=1), True),
        (timedelta(days=10), True),
    ],
)
def test_a_digest_is_due_once_the_interval_has_passed(
    age: timedelta, due: bool
) -> None:
    assert is_due(NOW - age, NOW, WEEK) == due


def test_after_10_days_the_window_covers_all_10() -> None:
    last_end = NOW - timedelta(days=10)

    assert digest_window(last_end, NOW, WEEK) == (last_end, NOW)


def test_after_30_days_the_window_is_capped_at_21() -> None:
    assert digest_window(NOW - timedelta(days=30), NOW, WEEK) == (
        NOW - timedelta(days=21),
        NOW,
    )
