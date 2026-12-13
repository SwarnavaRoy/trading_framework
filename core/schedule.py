"""Rebalance schedule generation and calendar logic.

Supports three rebalance frequencies:
- 'weekly': rebalances on a configurable weekday (Monday to Friday, default Friday).
  If the scheduled weekday is an exchange holiday, the holiday rule uses the
  PREVIOUS trading day as the signal date.
- 'biweekly': rebalances every 2nd weekly occurrence, anchored to a fixed anchor date
  so the biweekly cycle is deterministic and stable regardless of backtest start/end window.
- 'monthly': rebalances on the first trading day of each calendar month, matching V1's
  rebalance convention (N500_Momentum_V1.py line 305).

Timing Model Semantics:
Each ``ScheduleItem`` has:
- ``signal_date``: The trading day on whose close signals and rankings are evaluated.
- ``fill_date``: The next trading day on whose open orders are executed (or None for the
  latest signal date in suggest mode when tomorrow's trading day is not yet in the store).

Monthly Rebalancing Note:
In V1, both signals and simulated fills occurred at the close of the first trading day
of each month. Under the framework's standard execution model, 'monthly' means signals
are generated at the close of the first trading day of the month, and orders are filled
at the open of the next trading day (the second trading day of the month). For exact
V1 parity testing, ``execution.fill`` can be set to 'same_close'.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

WEEKDAY_MAP = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    "mon": 0,
    "monday": 0,
    "tue": 1,
    "tuesday": 1,
    "wed": 2,
    "wednesday": 2,
    "thu": 3,
    "thursday": 3,
    "fri": 4,
    "friday": 4,
    "sat": 5,
    "saturday": 5,
    "sun": 6,
    "sunday": 6,
}

VALID_FREQUENCIES = ("weekly", "biweekly", "monthly")


@dataclass(frozen=True)
class ScheduleItem:
    """A single rebalance event with signal date and execution fill date."""

    signal_date: pd.Timestamp
    fill_date: Optional[pd.Timestamp] = None


def parse_weekday(weekday: Union[int, str, None], default: int = 4) -> int:
    """Parse and validate a weekday representation (0=Mon, 4=Fri)."""
    if weekday is None:
        return default
    if isinstance(weekday, str):
        key = weekday.strip().lower()
        if key not in WEEKDAY_MAP:
            raise ValueError(
                f"invalid weekday name '{weekday}'; expected one of Mon-Sun"
            )
        wd = WEEKDAY_MAP[key]
    elif isinstance(weekday, int):
        if weekday not in WEEKDAY_MAP:
            raise ValueError(f"invalid weekday integer {weekday}; expected 0 (Mon) to 6 (Sun)")
        wd = weekday
    else:
        raise ValueError(f"weekday must be int or str, got {type(weekday).__name__}")
    if wd > 4:
        raise ValueError(
            f"weekday {weekday!r} is a weekend day ({wd}); NSE trading days are Mon-Fri (0-4)"
        )
    return wd


def clean_calendar(calendar: Any) -> pd.DatetimeIndex:
    """Normalize input calendar to a sorted, unique tz-naive DatetimeIndex at midnight."""
    if isinstance(calendar, pd.DatetimeIndex):
        idx = calendar
    elif isinstance(calendar, (pd.Series, list, tuple, np.ndarray)):
        idx = pd.DatetimeIndex(calendar)
    else:
        raise TypeError(
            f"calendar must be DatetimeIndex, Series or sequence of dates, got {type(calendar).__name__}"
        )
    if len(idx) == 0:
        return pd.DatetimeIndex([])
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.dropna().normalize().unique().sort_values()


def generate_schedule(
    calendar: Any,
    frequency: str = "monthly",
    weekday: Union[int, str, None] = None,
    anchor: Union[str, pd.Timestamp, None] = None,
    start: Union[str, pd.Timestamp, None] = None,
    end: Union[str, pd.Timestamp, None] = None,
) -> List[ScheduleItem]:
    """Generate a list of ScheduleItem(signal_date, fill_date) from a trading calendar.

    Parameters
    ----------
    calendar : DatetimeIndex or sequence of dates
        Actual trading dates sorted ascending (e.g. from PriceStore or ^CRSLDX index).
    frequency : {'weekly', 'biweekly', 'monthly'}
        Rebalancing frequency.
    weekday : int or str, optional
        Target day of week for weekly/biweekly (0='monday' .. 4='friday'). Default Friday (4).
    anchor : str or Timestamp, optional
        Reference anchor date for biweekly cycle stability.
    start : str or Timestamp, optional
        Earliest signal date to include.
    end : str or Timestamp, optional
        Latest signal date to include.
    """
    cal = clean_calendar(calendar)
    if len(cal) == 0:
        return []

    freq = str(frequency).strip().lower()
    if freq not in VALID_FREQUENCIES:
        raise ValueError(
            f"invalid frequency '{frequency}'; expected one of {VALID_FREQUENCIES}"
        )

    start_ts = pd.Timestamp(start).normalize() if start is not None else None
    end_ts = pd.Timestamp(end).normalize() if end is not None else None

    if freq == "monthly":
        raw_signal_dates = _generate_monthly_signals(cal)
    elif freq == "weekly":
        target_wd = parse_weekday(weekday, default=4)
        raw_signal_dates = _generate_weekly_signals(cal, target_wd)
    elif freq == "biweekly":
        target_wd = parse_weekday(weekday, default=4) if weekday is not None else None
        raw_signal_dates = _generate_biweekly_signals(cal, target_wd=target_wd, anchor=anchor)
    else:  # pragma: no cover
        raise ValueError(f"unhandled frequency '{freq}'")

    # Filter by start/end window
    signal_dates: List[pd.Timestamp] = []
    for s_dt in raw_signal_dates:
        if start_ts is not None and s_dt < start_ts:
            continue
        if end_ts is not None and s_dt > end_ts:
            continue
        signal_dates.append(s_dt)

    # Build ScheduleItems with fill_date as the next trading day in the calendar
    schedule: List[ScheduleItem] = []
    for s_dt in signal_dates:
        # Find next trading day in cal strictly after s_dt
        future_idx = cal[cal > s_dt]
        fill_dt = future_idx[0] if len(future_idx) > 0 else None
        schedule.append(ScheduleItem(signal_date=s_dt, fill_date=fill_dt))

    return schedule


def _generate_monthly_signals(cal: pd.DatetimeIndex) -> List[pd.Timestamp]:
    """First trading day of each calendar month (matching V1 convention)."""
    seen_months = set()
    signals: List[pd.Timestamp] = []
    for dt in cal:
        ym = (dt.year, dt.month)
        if ym not in seen_months:
            seen_months.add(ym)
            signals.append(dt)
    return signals


def _generate_weekly_signals(
    cal: pd.DatetimeIndex, target_wd: int
) -> List[pd.Timestamp]:
    """Weekly signals for target weekday, using the previous trading day on holidays."""
    if len(cal) == 0:
        return []

    min_date = cal.min()
    max_date = cal.max()

    # Generate all target weekday calendar dates from the week of min_date to max_date
    # Find the Monday of min_date's week and Friday of max_date's week
    week_start = min_date - pd.Timedelta(days=min_date.weekday())
    week_end = max_date + pd.Timedelta(days=(6 - max_date.weekday()))

    all_target_days = pd.date_range(week_start, week_end, freq=pd.DateOffset(days=1))
    all_target_days = all_target_days[all_target_days.weekday == target_wd]

    seen_signals = set()
    signals: List[pd.Timestamp] = []

    for target_dt in all_target_days:
        target_ts = pd.Timestamp(target_dt).normalize()
        # Find last trading day <= target_ts in cal
        prev_trading = cal[cal <= target_ts]
        if len(prev_trading) == 0:
            continue
        sig_dt = prev_trading[-1]
        # Only keep if not duplicate
        if sig_dt not in seen_signals:
            seen_signals.add(sig_dt)
            signals.append(sig_dt)

    signals.sort()
    return signals


def _generate_biweekly_signals(
    cal: pd.DatetimeIndex,
    target_wd: Optional[int] = None,
    anchor: Union[str, pd.Timestamp, None] = None,
) -> List[pd.Timestamp]:
    """Bi-weekly signals anchored to a fixed reference date for cycle stability."""
    if len(cal) == 0:
        return []

    if anchor is not None:
        anchor_ts = pd.Timestamp(anchor).normalize()
        if target_wd is None:
            target_wd = parse_weekday(anchor_ts.weekday())
    else:
        # Default anchor to the first trading day's week
        first_dt = cal.min()
        target_wd = parse_weekday(target_wd, default=4)
        anchor_ts = first_dt - pd.Timedelta(days=first_dt.weekday()) + pd.Timedelta(days=target_wd)

    # Base target date for anchor's week
    anchor_week_target = anchor_ts - pd.Timedelta(days=anchor_ts.weekday()) + pd.Timedelta(days=target_wd)

    min_date = cal.min()
    max_date = cal.max()

    week_start = min_date - pd.Timedelta(days=min_date.weekday())
    week_end = max_date + pd.Timedelta(days=(6 - max_date.weekday()))

    all_target_days = pd.date_range(week_start, week_end, freq=pd.DateOffset(days=1))
    all_target_days = all_target_days[all_target_days.weekday == target_wd]

    seen_signals = set()
    signals: List[pd.Timestamp] = []

    for target_dt in all_target_days:
        target_ts = pd.Timestamp(target_dt).normalize()
        week_diff = (target_ts - anchor_week_target).days // 7
        if week_diff % 2 != 0:
            continue

        prev_trading = cal[cal <= target_ts]
        if len(prev_trading) == 0:
            continue
        sig_dt = prev_trading[-1]
        if sig_dt not in seen_signals:
            seen_signals.add(sig_dt)
            signals.append(sig_dt)

    signals.sort()
    return signals


def next_rebalance(
    calendar: Any = None,
    frequency: str = "monthly",
    weekday: Union[int, str, None] = None,
    anchor: Union[str, pd.Timestamp, None] = None,
    today: Union[str, pd.Timestamp, None] = None,
) -> pd.Timestamp:
    """Return the next signal date on or after `today` (for suggest mode).

    If `today` is within the calendar, the exact schedule is used.
    If `today` is beyond the stored calendar (or calendar is None/empty), business
    days are projected forward, noting that exchange holidays beyond the calendar
    are unknown until updated.
    """
    freq = str(frequency).strip().lower()
    if freq not in VALID_FREQUENCIES:
        raise ValueError(
            f"invalid frequency '{frequency}'; expected one of {VALID_FREQUENCIES}"
        )

    today_ts = (
        pd.Timestamp(today).normalize()
        if today is not None
        else pd.Timestamp.now().normalize()
    )

    cal = clean_calendar(calendar) if calendar is not None else pd.DatetimeIndex([])

    # If today is within or before the calendar max date, check calendar schedule
    if len(cal) > 0 and today_ts <= cal.max():
        sched = generate_schedule(
            cal, frequency=freq, weekday=weekday, anchor=anchor, start=today_ts
        )
        if len(sched) > 0:
            return sched[0].signal_date

    # Project business days beyond stored calendar
    target_wd = parse_weekday(weekday, default=4)

    if freq == "monthly":
        # First business day of today_ts.month
        first_bday_curr = _first_business_day_of_month(today_ts.year, today_ts.month)
        if today_ts <= first_bday_curr:
            return first_bday_curr
        # Otherwise first business day of next month
        next_month = today_ts.month + 1 if today_ts.month < 12 else 1
        next_year = today_ts.year if today_ts.month < 12 else today_ts.year + 1
        return _first_business_day_of_month(next_year, next_month)

    elif freq == "weekly":
        # Find next occurrence of target_wd >= today_ts
        days_ahead = (target_wd - today_ts.weekday()) % 7
        return today_ts + pd.Timedelta(days=days_ahead)

    elif freq == "biweekly":
        anchor_ts = (
            pd.Timestamp(anchor).normalize()
            if anchor is not None
            else (cal.min() if len(cal) > 0 else today_ts)
        )
        anchor_week_target = (
            anchor_ts
            - pd.Timedelta(days=anchor_ts.weekday())
            + pd.Timedelta(days=target_wd)
        )

        candidate = today_ts + pd.Timedelta(days=(target_wd - today_ts.weekday()) % 7)
        while True:
            week_diff = (candidate - anchor_week_target).days // 7
            if week_diff % 2 == 0:
                return candidate
            candidate += pd.Timedelta(days=7)

    raise ValueError(f"unhandled frequency '{freq}'")  # pragma: no cover


def _first_business_day_of_month(year: int, month: int) -> pd.Timestamp:
    """Return the first Mon-Fri date in the given month."""
    dt = pd.Timestamp(year, month, 1)
    if dt.weekday() == 5:  # Saturday -> Monday
        return dt + pd.Timedelta(days=2)
    elif dt.weekday() == 6:  # Sunday -> Monday
        return dt + pd.Timedelta(days=1)
    return dt


def is_rebalance_day(
    date: Union[str, pd.Timestamp],
    calendar: Any = None,
    frequency: str = "monthly",
    weekday: Union[int, str, None] = None,
    anchor: Union[str, pd.Timestamp, None] = None,
) -> bool:
    """Check if `date` is a scheduled signal/rebalance date."""
    target_dt = pd.Timestamp(date).normalize()
    cal = clean_calendar(calendar) if calendar is not None else pd.DatetimeIndex([])

    if len(cal) > 0 and target_dt <= cal.max() and target_dt >= cal.min():
        sched = generate_schedule(
            cal, frequency=frequency, weekday=weekday, anchor=anchor
        )
        return any(item.signal_date == target_dt for item in sched)

    # Beyond or without calendar: check against next_rebalance from target_dt
    next_reb = next_rebalance(
        calendar=cal, frequency=frequency, weekday=weekday, anchor=anchor, today=target_dt
    )
    return target_dt == next_reb
