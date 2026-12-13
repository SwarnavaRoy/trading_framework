"""Standard "evaluate all stocks as of a date" computation (no engine, no loop).

``evaluate_universe`` scores every stock, runs the entry filters, ranks, and returns a
per-stock table plus the market regime. Only rows with date <= ``as_of`` are used.
Sub-Task 5's engine calls this once per rebalance date and then applies exits
(``first_exit`` with ``Evaluation.exit_rank``) and entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .base import validate_spec
from .ranking import exit_rank as _exit_rank
from .ranking import rank_table

DEFAULT_SCORE = "momentum_score"
DEFAULT_ENTRY_FILTERS = ("near_high_gate", "monthly_rsi_gate", "dma_gate")


@dataclass
class Evaluation:
    """``table``: DataFrame indexed by symbol, sorted by rank. Columns:

    ``price`` (close on as_of, or the last available close), ``real_close_today`` (the stock
    has a real, non-NaN close exactly on as_of), ``score``, ``rank`` (all scored),
    ``eligible_rank`` (among stocks passing all filters, NaN if not eligible),
    ``passes_all``, and for each filter ``pass_<block>`` (bool) and ``<block>_value``.
    ``regime``: "BULL"/"BEAR", or None when no regime block was given.
    ``filter_columns``: the ``pass_*`` column names, in order.
    """

    as_of: pd.Timestamp
    table: pd.DataFrame
    regime: Optional[str]
    filter_columns: List[str]

    def eligible(self) -> List[str]:
        """Symbols passing all filters, best first."""
        return list(self.table.index[self.table["passes_all"]])

    def exit_rank(self, symbol: str) -> Optional[int]:
        """Exit rank against the eligible pool (V1 convention); None if not scored."""
        return _exit_rank(self.table, symbol)


def evaluate_universe(
    closes: pd.DataFrame,
    as_of,
    score: Any = DEFAULT_SCORE,
    entry_filters: Sequence[Any] = DEFAULT_ENTRY_FILTERS,
    index_close: Optional[pd.Series] = None,
    regime: Any = None,
) -> Evaluation:
    """Evaluate every column of ``closes`` (dates x symbols, NaN where no bar) as of ``as_of``.

    ``score`` and each entry filter are block specs (name, ``(name, params)`` or
    ``{"block":..., "params":...}``) validated through the registry. ``regime`` is a spec
    for a regime block; it is evaluated on ``index_close`` (a Series of the index closes).
    Stocks that are not scored (history < min_history) are left out of the table.
    """
    as_of = pd.Timestamp(as_of)
    score_block, score_params = validate_spec(score, "score")
    filters = [validate_spec(spec, "entry_filter") for spec in entry_filters]
    regime_state: Optional[str] = None
    if regime is not None:
        reg_block, reg_params = validate_spec(regime, "regime")
        if index_close is None:
            raise ValueError("a regime block needs 'index_close'")
        regime_state = reg_block(index_close, as_of, **reg_params)

    window = closes.loc[closes.index <= as_of]

    names: List[str] = []  # unique column stem per filter
    for block, _ in filters:
        name, k = block.name, 2
        while name in names:
            name, k = f"{block.name}_{k}", k + 1
        names.append(name)
    pass_cols = [f"pass_{n}" for n in names]

    rows: Dict[str, Dict[str, Any]] = {}
    for sym in window.columns:
        col = window[sym]
        sc = score_block(col, as_of, **score_params)
        if np.isnan(sc):
            continue
        valid = col.dropna()
        valid = valid[valid > 0]
        row: Dict[str, Any] = {
            "price": float(valid.iloc[-1]),
            "real_close_today": bool(as_of in col.index and not np.isnan(col.loc[as_of])),
            "score": float(sc),
        }
        ok = True
        for (block, params), n in zip(filters, names):
            res = block(col, as_of, **params)
            row[f"pass_{n}"] = bool(res.passed)
            row[f"{n}_value"] = float(res.value)
            ok = ok and bool(res.passed)
        row["passes_all"] = ok
        rows[sym] = row

    base_cols = ["price", "real_close_today", "score", "rank", "eligible_rank", "passes_all"]
    if not rows:
        empty = pd.DataFrame(columns=base_cols + pass_cols)
        empty.index.name = "symbol"
        return Evaluation(as_of, empty, regime_state, pass_cols)

    info = pd.DataFrame.from_dict(rows, orient="index")
    ranks = rank_table(info["score"], info["passes_all"])
    table = ranks[["rank", "eligible_rank"]].join(info)
    extra = [c for c in table.columns if c not in base_cols]
    table = table[base_cols + extra]
    table.index.name = "symbol"
    return Evaluation(as_of, table, regime_state, pass_cols)
