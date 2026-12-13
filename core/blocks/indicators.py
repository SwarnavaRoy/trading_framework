"""Pure helpers shared by the blocks (no I/O, no state)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd


def history(close: pd.Series, as_of=None) -> pd.Series:
    """A stock's own usable close history up to and including ``as_of``.

    Drops NaN and non-positive closes (as V1 does: ``s.dropna(); s = s[s > 0]``), then
    keeps only rows with date <= ``as_of``. All positional indexing in the blocks
    (iloc[-22], iloc[-64], ...) is on this series, never on the union calendar.
    """
    s = close.dropna()
    s = s[s > 0]
    if not s.index.is_monotonic_increasing:
        raise ValueError("close series must be sorted by date")
    if as_of is not None:
        n = int(s.index.searchsorted(pd.Timestamp(as_of), side="right"))
        s = s.iloc[:n]
    return s


def wilder_rsi(values, period: int) -> np.ndarray:
    """Wilder RSI over ``values`` (port of V1 ``wilder_rsi``).

    avg_gain / avg_loss = ewm(alpha=1/period, adjust=False); RSI = 100 - 100/(1+RS);
    avg_loss == 0 -> RSI 100. The first element is NaN (no diff).
    """
    s = pd.Series(np.asarray(values, dtype=float))
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi[(avg_loss == 0.0) & avg_gain.notna()] = 100.0
    return rsi.values


def month_ordinal(ts) -> int:
    ts = pd.Timestamp(ts)
    return ts.year * 12 + (ts.month - 1)


def completed_month_end_closes(hist: pd.Series, as_of=None) -> Tuple[np.ndarray, np.ndarray]:
    """Last close of each calendar month, COMPLETED months only.

    The month containing ``as_of`` is excluded (the rebalance happens inside it).
    ``as_of`` defaults to the last date of ``hist``. Returns ``(month_ordinals, closes)``.
    """
    if len(hist) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=float)
    idx = hist.index
    ords = np.asarray(idx.year, dtype=np.int64) * 12 + (np.asarray(idx.month, dtype=np.int64) - 1)
    is_last = np.append(ords[1:] != ords[:-1], True)
    m_ord = ords[is_last]
    m_val = hist.values.astype(float)[is_last]
    ref: Optional[int] = month_ordinal(as_of if as_of is not None else idx[-1])
    keep = m_ord < ref
    return m_ord[keep], m_val[keep]
