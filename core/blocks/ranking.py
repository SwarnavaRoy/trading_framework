"""Ranking helpers (ties broken by symbol alphabetically, rank 1 = highest score).

Exit-rank convention (checked against ``N500_Momentum_V1.py`` lines 380-397 and 410):

* ``rank``          = rank among ALL scored stocks (V1 shows it in the Excel only).
* ``eligible_rank`` = rank among stocks that PASS every entry filter (the eligible pool).
* V1 uses ``eligible_rank`` for entries AND for the rotation exit. A held stock that no
  longer passes the filters is NOT sold for that (filters are entry-only); its exit rank
  is where its score would sit among the eligible stocks:
  ``1 + number of eligible stocks that sort before it`` under the key ``(-score, symbol)``.
* A held stock that is not scored at all (not in the table) has no exit rank (``None``)
  and the rotation exit sells it.

Note: the V3 prompt text (line 302) says rank among ALL scored stocks, but the V1 code
(which the V1 parity check compares against) uses the eligible pool. The code wins;
``rank`` (all scored) is still in the table for anyone who wants it.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def rank_table(scores: pd.Series, eligible: Optional[pd.Series] = None) -> pd.DataFrame:
    """Rank table indexed by symbol, sorted by rank.

    ``scores``: Series symbol -> score (NaN scores are dropped: not scored).
    ``eligible``: Series symbol -> bool (all True if omitted).
    Columns: ``score``, ``rank`` (1..N over all scored), ``eligible``,
    ``eligible_rank`` (1..M over eligible stocks, NaN if not eligible).
    """
    scores = scores.dropna().astype(float)
    if eligible is None:
        elig = pd.Series(True, index=scores.index)
    else:
        elig = eligible.reindex(scores.index).fillna(False).astype(bool)
    order = sorted(scores.index, key=lambda s: (-scores[s], s))
    rank = {s: i + 1 for i, s in enumerate(order)}
    elig_order = [s for s in order if elig[s]]
    elig_rank = {s: i + 1 for i, s in enumerate(elig_order)}
    out = pd.DataFrame(
        {
            "score": [scores[s] for s in order],
            "rank": [rank[s] for s in order],
            "eligible": [bool(elig[s]) for s in order],
            "eligible_rank": [float(elig_rank[s]) if s in elig_rank else np.nan for s in order],
        },
        index=pd.Index(order, name="symbol"),
    )
    out["rank"] = out["rank"].astype(int)
    return out


def exit_rank(table: pd.DataFrame, symbol: str) -> Optional[int]:
    """Exit rank of a held stock against the eligible pool (V1 ``exit_rank``).

    ``None`` if the stock is not in ``table`` (not scored on this date).
    """
    if symbol not in table.index:
        return None
    er = table.at[symbol, "eligible_rank"]
    if not np.isnan(er):
        return int(er)
    key = (-float(table.at[symbol, "score"]), symbol)
    flag = "eligible" if "eligible" in table.columns else "passes_all"  # rank_table / evaluate table
    elig = table[table[flag].astype(bool)]
    return 1 + sum(1 for s, sc in zip(elig.index, elig["score"]) if (-float(sc), s) < key)
