"""Momentum score block (port of V1 lines 344-353 and the V3 prompt score formula)."""

from __future__ import annotations

import numpy as np

from .base import Param, define_block, int_list, number_list, positive_int
from .indicators import history


def _check_score(p) -> None:
    if len(p["lookbacks"]) != len(p["weights"]):
        raise ValueError("'lookbacks' and 'weights' must have the same length")
    if p["min_history"] <= max(p["lookbacks"]):
        raise ValueError("'min_history' must be greater than the largest lookback")


@define_block(
    "momentum_score",
    "score",
    params=[
        Param("lookbacks", (21, 63, 126, 252), "lookback windows in trading days (1M, 3M, 6M, 12M)", int_list),
        Param("weights", (0.15, 0.40, 0.30, 0.15), "weight of each lookback return", number_list),
        Param("min_history", 262, "minimum rows of the stock's own history, else not scored", positive_int),
    ],
    cross_check=_check_score,
)
def momentum_score(close, as_of, lookbacks, weights, min_history):
    """Weighted sum of percent returns over the lookbacks; NaN if history < min_history.

    ret = (close[today] - close[today - lb]) / close[today - lb] * 100, positional on the
    stock's own non-NaN history up to ``as_of`` (iloc[-22], iloc[-64], iloc[-127], iloc[-253]
    for the default lookbacks).
    """
    v = history(close, as_of).values.astype(float)
    n = len(v)
    if n < min_history:
        return float("nan")
    p_today = v[n - 1]
    rets = [(p_today - v[n - 1 - lb]) / v[n - 1 - lb] * 100.0 for lb in lookbacks]
    return float(sum(r * w for r, w in zip(rets, weights)))
