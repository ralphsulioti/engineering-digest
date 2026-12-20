"""When a digest is due, and the window of articles it covers."""

from datetime import date, datetime, timedelta

# The longest window a digest covers, so a long break doesn't make one unreadably long.
MAX_WINDOW = timedelta(days=21)


def next_digest_day(last_end: datetime, interval_days: int) -> date:
    """The local calendar day the next digest is due: `interval_days` after the day of `last_end`."""
    return last_end.astimezone().date() + timedelta(days=interval_days)


def is_due(last_end: datetime | None, now: datetime, interval_days: int) -> bool:
    """Whether a digest is due at `now`, given where the last one ended (None if there's none yet).

    Days are counted on the local calendar, so a daily run that starts a few seconds earlier than
    last week's still writes the digest on the same weekday.
    """
    return last_end is None or now.astimezone().date() >= next_digest_day(
        last_end, interval_days
    )


def digest_window(
    last_end: datetime | None, now: datetime, interval_days: int
) -> tuple[datetime, datetime]:
    """The window a digest written at `now` covers, as (start, end).

    It starts where the last digest ended, or `interval_days` back for the first one, and covers
    at most MAX_WINDOW.
    """
    start = last_end or now - timedelta(days=interval_days)
    return max(start, now - MAX_WINDOW), now
