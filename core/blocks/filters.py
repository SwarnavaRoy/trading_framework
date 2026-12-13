"""Entry filter blocks (apply to NEW ENTRIES only; never used as exit triggers).

Each returns ``FilterResult(passed, value)``. A stock with too little history FAILS
(value NaN). Ports of V1 lines 355-367 and the V3 prompt "ENTRY FILTERS" section.
"""

from __future__ import annotations

import numpy as np

from .base import FilterResult, Param, define_block, fraction, positive_int, rsi_level
from .indicators import completed_month_end_closes, history, wilder_rsi

_NAN = float("nan")


def _check_rsi(p) -> None:
    if p["rsi_min"] > p["rsi_max"]:
        raise ValueError("'rsi_min' must be <= 'rsi_max'")


@define_block(
    "monthly_rsi_gate",
    "entry_filter",
    params=[
        Param("period", 14, "Wilder RSI period, in months", positive_int),
        Param("rsi_min", 50, "lower bound, inclusive", rsi_level),
        Param("rsi_max", 70, "upper bound, inclusive", rsi_level),
    ],
    cross_check=_check_rsi,
)
def monthly_rsi_gate(close, as_of, period, rsi_min, rsi_max):
    """Pass if the monthly Wilder RSI of the last completed month is within [rsi_min, rsi_max].

    Month-end closes of COMPLETED months only (the month containing ``as_of`` is excluded).
    Needs at least period + 1 month-ends, else FAIL. ``value`` is the RSI (NaN if not computable).
    """
    _, m_close = completed_month_end_closes(history(close, as_of), as_of)
    if len(m_close) < period + 1:
        return FilterResult(False, _NAN)
    val = float(wilder_rsi(m_close, period)[-1])
    if np.isnan(val):
        return FilterResult(False, _NAN)
    return FilterResult(bool(rsi_min <= val <= rsi_max), val)


@define_block(
    "dma_gate",
    "entry_filter",
    params=[Param("period", 200, "moving-average length in trading days", positive_int)],
)
def dma_gate(close, as_of, period):
    """Pass if price > mean of the last ``period`` closes (strictly above). FAIL if fewer rows.

    ``value`` is the moving average (NaN if not enough history).
    """
    v = history(close, as_of).values.astype(float)
    n = len(v)
    if n < period:
        return FilterResult(False, _NAN)
    dma = float(v[n - period : n].mean())
    return FilterResult(bool(v[n - 1] > dma), dma)


@define_block(
    "near_high_gate",
    "entry_filter",
    params=[
        Param("lookback", 252, "trading days in the high window (including today)", positive_int),
        Param("pct", 0.20, "allowed drop from the high, as a fraction (0.20 = within 20%)", fraction),
    ],
)
def near_high_gate(close, as_of, lookback, pct):
    """Pass if price >= high * (1 - pct), high = max of the last ``lookback`` closes incl. today.

    FAIL if fewer than ``lookback`` rows. ``value`` is the high (NaN if not enough history).
    """
    v = history(close, as_of).values.astype(float)
    n = len(v)
    if n < lookback:
        return FilterResult(False, _NAN)
    high = float(v[n - lookback : n].max())
    return FilterResult(bool(v[n - 1] >= high * (1.0 - pct)), high)
