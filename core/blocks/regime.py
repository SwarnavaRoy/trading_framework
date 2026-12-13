"""Regime filter block (port of the V3 prompt "REGIME FILTER" section)."""

from __future__ import annotations

from .base import BEAR, BULL, Param, boolean, define_block, nonempty_str, positive_int
from .indicators import history


@define_block(
    "regime_filter",
    "regime",
    params=[
        Param("index_symbol", "^CRSLDX", "index whose closes the engine passes in (not used by the maths)", nonempty_str),
        Param("dma_period", 200, "moving-average length in trading days", positive_int),
        Param("default_bull", True, "regime to report when the index has fewer than dma_period rows (True = BULL)", boolean),
    ],
)
def regime_filter(index_close, as_of, index_symbol, dma_period, default_bull):
    """'BULL' if index close > mean of its last ``dma_period`` closes, else 'BEAR'.

    Close equal to the DMA is BEAR. With fewer than ``dma_period`` rows up to ``as_of`` the
    result is BULL (``default_bull=True``, as in V3) or BEAR. The engine picks the series
    named by ``index_symbol``; this function only sees the closes.
    """
    v = history(index_close, as_of).values.astype(float)
    n = len(v)
    if n < dma_period:
        return BULL if default_bull else BEAR
    return BULL if v[n - 1] > v[n - dma_period : n].mean() else BEAR
