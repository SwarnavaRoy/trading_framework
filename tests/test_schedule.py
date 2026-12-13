"""Unit tests for core.schedule (weekly, biweekly, monthly, holiday rules, next_rebalance, is_rebalance_day)."""

import pandas as pd
import pytest

from core.schedule import (
    ScheduleItem,
    clean_calendar,
    generate_schedule,
    is_rebalance_day,
    next_rebalance,
    parse_weekday,
)


def _make_calendar(dates):
    return pd.DatetimeIndex([pd.Timestamp(d).normalize() for d in dates])


def test_parse_weekday():
    assert parse_weekday(0) == 0
    assert parse_weekday(4) == 4
    assert parse_weekday("mon") == 0
    assert parse_weekday("Monday") == 0
    assert parse_weekday("fri") == 4
    assert parse_weekday("Friday") == 4
    assert parse_weekday(None, default=4) == 4

    with pytest.raises(ValueError, match="invalid weekday name"):
        parse_weekday("funday")
    with pytest.raises(ValueError, match="invalid weekday integer"):
        parse_weekday(9)
    with pytest.raises(ValueError, match="weekend day"):
        parse_weekday("saturday")
    with pytest.raises(ValueError, match="weekend day"):
        parse_weekday(5)


def test_clean_calendar():
    raw = ["2024-01-05", "2024-01-02", "2024-01-02", "2024-01-03"]
    cal = clean_calendar(raw)
    assert list(cal) == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
        pd.Timestamp("2024-01-05"),
    ]
    assert len(clean_calendar([])) == 0


def test_weekly_normal_week():
    # 2 weeks of full Mon-Fri trading days
    dates = pd.date_range("2024-01-08", "2024-01-19", freq="B")  # Mon 8 to Fri 19
    cal = clean_calendar(dates)

    sched = generate_schedule(cal, frequency="weekly", weekday="friday")
    assert len(sched) == 2

    # Week 1: signal Friday Jan 12, fill Monday Jan 15
    assert sched[0].signal_date == pd.Timestamp("2024-01-12")
    assert sched[0].fill_date == pd.Timestamp("2024-01-15")

    # Week 2: signal Friday Jan 19, fill None (end of calendar)
    assert sched[1].signal_date == pd.Timestamp("2024-01-19")
    assert sched[1].fill_date is None


def test_weekly_holiday_rule_friday_holiday():
    # Week where Friday (Jan 26) is a Republic Day holiday: trading days Mon 22 - Thu 25, then Mon 29
    dates = [
        "2024-01-22", "2024-01-23", "2024-01-24", "2024-01-25", # Thu is last trading day
        "2024-01-29", "2024-01-30", # Next week
    ]
    cal = _make_calendar(dates)

    sched = generate_schedule(cal, frequency="weekly", weekday="friday")
    assert len(sched) >= 1

    # Scheduled Friday 2024-01-26 is holiday -> previous trading day is Thu 2024-01-25
    assert sched[0].signal_date == pd.Timestamp("2024-01-25")
    # Fill date is next trading day: Mon 2024-01-29
    assert sched[0].fill_date == pd.Timestamp("2024-01-29")


def test_weekly_holiday_rule_monday_holiday_previous_week_boundary():
    # Scheduled weekday is Monday.
    # Week 1 ends on Fri 2023-12-29.
    # Week 2 starts on Mon 2024-01-01 (holiday, not in calendar). Trading starts Tue 2024-01-02.
    dates = [
        "2023-12-27", "2023-12-28", "2023-12-29", # Wed-Fri
        "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", # Tue-Fri
        "2024-01-08", # Next Mon
    ]
    cal = _make_calendar(dates)

    sched = generate_schedule(cal, frequency="weekly", weekday="monday")

    # Target Mon 2024-01-01 is not a trading day -> previous trading day is Fri 2023-12-29
    # Fill date is Tue 2024-01-02
    item = next(s for s in sched if s.signal_date == pd.Timestamp("2023-12-29"))
    assert item.fill_date == pd.Timestamp("2024-01-02")


def test_biweekly_cycle_stability():
    # Full calendar 2020 to 2023
    dates = pd.date_range("2020-01-01", "2023-12-31", freq="B")
    cal = clean_calendar(dates)

    anchor = "2020-01-03"  # A Friday

    # Full schedule
    full_sched = generate_schedule(
        cal, frequency="biweekly", weekday="friday", anchor=anchor
    )
    full_signals = [s.signal_date for s in full_sched]

    # Partial window 2022 to 2023
    sub_sched = generate_schedule(
        cal, frequency="biweekly", weekday="friday", anchor=anchor,
        start="2022-01-01", end="2023-12-31"
    )
    sub_signals = [s.signal_date for s in sub_sched]

    # Expected subset from full
    expected = [d for d in full_signals if pd.Timestamp("2022-01-01") <= d <= pd.Timestamp("2023-12-31")]
    assert sub_signals == expected
    assert len(sub_signals) > 0


def test_monthly_first_trading_day_and_year_boundary():
    # Calendar spanning Dec 2023 and Jan 2024
    # Dec 1 is Friday (trading day).
    # Jan 1 is Monday (let's say holiday, first trading day is Jan 2).
    # Feb 1 is Thursday (trading day).
    dates = [
        "2023-12-01", "2023-12-04", "2023-12-29",
        "2024-01-02", "2024-01-03", "2024-01-31",
        "2024-02-01", "2024-02-02",
    ]
    cal = _make_calendar(dates)

    sched = generate_schedule(cal, frequency="monthly")
    assert len(sched) == 3

    # Dec 2023: first trading day Dec 1, fill is Dec 4
    assert sched[0].signal_date == pd.Timestamp("2023-12-01")
    assert sched[0].fill_date == pd.Timestamp("2023-12-04")

    # Jan 2024: first trading day Jan 2 (Jan 1 was holiday), fill is Jan 3
    assert sched[1].signal_date == pd.Timestamp("2024-01-02")
    assert sched[1].fill_date == pd.Timestamp("2024-01-03")

    # Feb 2024: first trading day Feb 1, fill is Feb 2
    assert sched[2].signal_date == pd.Timestamp("2024-02-01")
    assert sched[2].fill_date == pd.Timestamp("2024-02-02")


def test_monthly_month_starting_on_weekend():
    # June 2024 starts on Saturday (June 1). First trading day is Monday June 3.
    dates = [
        "2024-05-31", # Fri
        "2024-06-03", # Mon (first trading day of June)
        "2024-06-04", # Tue (fill day)
    ]
    cal = _make_calendar(dates)

    sched = generate_schedule(cal, frequency="monthly", start="2024-06-01")
    assert len(sched) == 1
    assert sched[0].signal_date == pd.Timestamp("2024-06-03")
    assert sched[0].fill_date == pd.Timestamp("2024-06-04")


def test_last_signal_date_has_no_fill_date():
    dates = ["2024-01-02", "2024-01-03", "2024-02-01"]
    cal = _make_calendar(dates)

    sched = generate_schedule(cal, frequency="monthly")
    assert len(sched) == 2
    assert sched[0].fill_date == pd.Timestamp("2024-01-03")
    assert sched[1].signal_date == pd.Timestamp("2024-02-01")
    assert sched[1].fill_date is None  # No future trading day in store yet


def test_next_rebalance_within_and_beyond_calendar():
    dates = pd.date_range("2024-01-01", "2024-03-31", freq="B")
    cal = clean_calendar(dates)

    # Within calendar:
    # 1. On Jan 15 (Monday), next Friday rebalance is Jan 19
    reb = next_rebalance(cal, frequency="weekly", weekday="friday", today="2024-01-15")
    assert reb == pd.Timestamp("2024-01-19")

    # 2. On Jan 19 (Friday, rebalance day), next_rebalance returns Jan 19 itself
    reb_today = next_rebalance(cal, frequency="weekly", weekday="friday", today="2024-01-19")
    assert reb_today == pd.Timestamp("2024-01-19")

    # 3. Monthly on Jan 15 -> next monthly is Feb 1
    reb_m = next_rebalance(cal, frequency="monthly", today="2024-01-15")
    assert reb_m == pd.Timestamp("2024-02-01")

    # Beyond stored calendar (e.g. today is 2026-05-10):
    # Monthly: May 10 -> next first business day is June 1, 2026 (Monday)
    reb_future_m = next_rebalance(cal, frequency="monthly", today="2026-05-10")
    assert reb_future_m == pd.Timestamp("2026-06-01")

    # Weekly: on a Tuesday (2026-05-12), next Friday is 2026-05-15
    reb_future_w = next_rebalance(cal, frequency="weekly", weekday="friday", today="2026-05-12")
    assert reb_future_w == pd.Timestamp("2026-05-15")

    # Biweekly: project forward matching anchor
    reb_future_bi = next_rebalance(
        cal, frequency="biweekly", weekday="friday", anchor="2026-05-01", today="2026-05-02"
    )
    assert reb_future_bi == pd.Timestamp("2026-05-15")


def test_is_rebalance_day():
    dates = [
        "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
        "2024-02-01", "2024-02-02",
    ]
    cal = _make_calendar(dates)

    # Monthly rebalance days are 2024-01-02 and 2024-02-01
    assert is_rebalance_day("2024-01-02", cal, frequency="monthly") is True
    assert is_rebalance_day("2024-01-03", cal, frequency="monthly") is False
    assert is_rebalance_day("2024-02-01", cal, frequency="monthly") is True

    # Weekly Friday rebalance day is 2024-01-05
    assert is_rebalance_day("2024-01-05", cal, frequency="weekly", weekday="friday") is True
    assert is_rebalance_day("2024-01-04", cal, frequency="weekly", weekday="friday") is False


def test_schedule_invalid_inputs():
    dates = ["2024-01-02", "2024-01-03"]
    cal = _make_calendar(dates)

    with pytest.raises(ValueError, match="invalid frequency"):
        generate_schedule(cal, frequency="daily")

    with pytest.raises(ValueError, match="invalid frequency"):
        next_rebalance(cal, frequency="quarterly")

    # Empty calendar
    assert generate_schedule([], frequency="monthly") == []
