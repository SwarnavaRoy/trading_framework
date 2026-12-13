"""Synthetic price panels and strategies for the engine/backtest tests (no data files, no network).

All panels use ``N`` business days from Monday 2024-01-01, so weekly (Friday) signal dates fall on
positions 4, 9, 14, 19, 24, 29 (2024-01-05, 01-12, 01-19, 01-26, 02-02, 02-09) and the next
trading day is the following Monday. Stocks are simple compound ramps, so ranks and expected
quantities can be worked out by hand.
"""

import copy

import numpy as np
import pandas as pd

from core.pricedata import PriceFrames
from core.strategy import validate_strategy_dict

N = 30
FRIDAYS = [4, 9, 14, 19, 24, 29]


def calendar(n=N):
    return pd.bdate_range("2024-01-01", periods=n)


def ramp(g, n=N, base=100.0):
    """base * (1 + g) ** t."""
    return base * (1.0 + g) ** np.arange(n)


def make_data(paths, n=N, open_factor=None, index=None, meta=None):
    """``PriceFrames`` from ``{symbol: array}``; opens = close * open_factor when given."""
    idx = calendar(n)
    closes = pd.DataFrame({k: pd.Series(np.asarray(v, dtype=float), index=idx) for k, v in paths.items()})
    opens = closes * open_factor if open_factor is not None else None
    index_close = pd.Series(np.asarray(index, dtype=float), index=idx) if index is not None else None
    return PriceFrames(closes=closes, opens=opens, index_close=index_close, meta=meta or {})


BASE = {
    "name": "synthetic",
    "universe": ["A"],
    "benchmark": "IDX",
    "schedule": {"frequency": "weekly"},
    "execution": {"signal_on": "close", "fill": "same_close"},
    "capital": {"initial_capital": 1_000_000, "n_hold": 3},
    "score": {"block": "momentum_score", "params": {"lookbacks": [2], "weights": [1.0], "min_history": 4}},
    "entry_filters": [
        {"block": "near_high_gate", "params": {"lookback": 3, "pct": 0.20}},
        {"block": "dma_gate", "params": {"period": 3}},
    ],
    "regime": None,
    "exits": [],
    "costs": {},
    "cash_rate": 0.0,
}


def make_strategy(symbols, n_hold=3, rank_exit=None, sl=0.15, trail=0.20, **sections):
    """Small strategy: 2-day-return score, 3-bar near-high and DMA gates, weekly Friday signals."""
    d = copy.deepcopy(BASE)
    d["universe"] = list(symbols)
    d["capital"]["n_hold"] = n_hold
    d["exits"] = [
        {"block": "hard_stop", "params": {"sl_pct": sl}},
        {"block": "trailing_stop", "params": {"trail_pct": trail}},
        {"block": "rank_rotation", "params": {"rank_exit": rank_exit or n_hold}},
    ]
    for key, value in sections.items():
        if isinstance(value, dict) and isinstance(d.get(key), dict):
            d[key].update(value)
        else:
            d[key] = value
    return validate_strategy_dict(d)


def bear_index(n=N):
    """Index that is BULL at 4 and 9, BEAR at 14 (84 < mean 89) and BULL again from 19 (99 > 96), 3-bar DMA."""
    out = np.empty(n)
    for t in range(n):
        if t <= 9:
            out[t] = 100 + t
        elif t <= 14:
            out[t] = 109 - 5 * (t - 9)
        else:
            out[t] = 84 + 3 * (t - 14)
    return out
