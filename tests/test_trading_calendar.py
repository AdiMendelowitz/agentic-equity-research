"""NYSE trading-day arithmetic in aer.utils.trading_calendar."""

from __future__ import annotations

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest

from aer.utils.trading_calendar import (
    add_trading_days,
    is_trading_day,
    last_completed_session,
    trading_days_between,
)

ET = ZoneInfo("America/New_York")
THANKSGIVING_2026 = date(2026, 11, 26)


def test_add_trading_days_skips_a_weekend() -> None:
    assert add_trading_days(date(2026, 12, 11), 1) == date(2026, 12, 14)
    assert add_trading_days(date(2026, 12, 14), -1) == date(2026, 12, 11)


def test_add_trading_days_skips_a_holiday() -> None:
    assert add_trading_days(date(2026, 11, 25), 1) == date(2026, 11, 27)
    assert add_trading_days(date(2026, 11, 27), -1) == date(2026, 11, 25)


def test_add_trading_days_zero_rolls_a_non_session_forward() -> None:
    assert add_trading_days(date(2026, 12, 12), 0) == date(2026, 12, 14)
    assert add_trading_days(THANKSGIVING_2026, 0) == date(2026, 11, 27)
    assert add_trading_days(date(2026, 12, 11), 0) == date(2026, 12, 11)


def test_trading_days_between_counts_sessions_after_start_up_to_end() -> None:
    assert trading_days_between(date(2026, 11, 20), date(2026, 11, 27)) == 4
    assert trading_days_between(date(2026, 12, 11), date(2026, 12, 14)) == 1
    assert trading_days_between(date(2026, 12, 11), date(2026, 12, 11)) == 0
    assert trading_days_between(date(2026, 11, 27), date(2026, 11, 20)) == -4


def test_is_trading_day_is_false_on_a_holiday_and_a_weekend() -> None:
    assert not is_trading_day(THANKSGIVING_2026)
    assert not is_trading_day(date(2026, 12, 12))
    assert is_trading_day(date(2026, 12, 11))


def test_last_completed_session_changes_at_the_16_00_et_close() -> None:
    assert last_completed_session(datetime(2026, 12, 11, 15, 59, tzinfo=ET)) == date(2026, 12, 10)
    assert last_completed_session(datetime(2026, 12, 11, 16, 0, tzinfo=ET)) == date(2026, 12, 11)


def test_last_completed_session_looks_back_over_a_weekend_and_converts_to_et() -> None:
    assert last_completed_session(datetime(2026, 12, 14, 10, 0, tzinfo=ET)) == date(2026, 12, 11)
    assert last_completed_session(datetime(2026, 12, 11, 21, 30, tzinfo=UTC)) == date(2026, 12, 11)
    assert last_completed_session(datetime(2026, 12, 11, 20, 30, tzinfo=UTC)) == date(2026, 12, 10)


def test_last_completed_session_needs_a_timezone_aware_datetime() -> None:
    with pytest.raises(ValueError):
        last_completed_session(datetime(2026, 12, 11, 17, 0))
