"""Shared strategy evaluation step (used by the backtest and by suggest mode).

``evaluate(strategy, as_of, holdings, data, cash=None) -> EvaluationResult`` runs the V3
"FULL REBALANCING SEQUENCE" for ONE signal date, steps 2-8, without simulating anything:

* mark held positions to market (last close <= as_of, forward-filled like V1),
* ratchet each position's peak with that price,
* regime state (only if the strategy has a ``regime`` section),
* ``blocks.evaluate_universe`` (momentum score + entry filters + ranks) on closes <= as_of,
* ordered exits (``blocks.first_exit``; reasons SL / Trail / Regime / Rotation),
* entries: fill empty slots with the best-ranked eligible stocks (V1 conventions below),
* return a TRADE LIST of intended BUY / SELL / HOLD actions.

It does NOT fill orders, deduct costs or accrue interest: that is the caller's job
(``core.backtest`` simulates fills; suggest mode prints the list). The cash accrual step
(step 1) therefore also lives in the caller.

V1 conventions reproduced (``N500_Momentum_V1.py`` lines 331-466)
-----------------------------------------------------------------
* Price of a held stock = last non-NaN close <= as_of (forward fill, never looks ahead).
* Peak ratchet: ``peak = max(peak, price)`` before the exit checks.
* Rotation / entry rank = rank among the ELIGIBLE pool (see ``core.blocks.ranking``).
  Entry candidates: ``eligible_rank <= rank_exit`` (``rank_exit`` is read from the strategy's
  ``rank_rotation`` exit; when the strategy has no rotation exit, ``capital.n_hold`` is used),
  not already held, with a REAL (non-forward-filled) close on ``as_of``.
* Sizing: ``allocation = (value of the positions kept + cash incl. estimated sale proceeds)
  / n_hold`` is fixed ONCE per date after exits and before entries; each entry buys
  ``floor(allocation / price)`` whole units and is skipped (next candidate tried) when
  ``qty < 1`` or ``qty * price > cash``. Existing positions are not rebalanced.
  Sale proceeds and sizes are estimated at the as_of close (``ref_price``) with no costs; the
  backtest re-computes the allocation at fill time from the real fill prices and cash
  (identical to this one for ``same_close`` fills with zero costs).
* Regime BEAR (only if ``strategy.regime`` is set): with ``exit_all`` every position is sold
  with reason "Regime" AFTER the SL and Trail checks (so those labels win, as in V3); a
  ``regime_exit`` block is inserted before ``rank_rotation`` if the exits list lacks one.
  With ``skip_entries`` no entries are made.

``holdings``: ``{symbol: Holding | dict}`` where a dict has ``qty``, ``entry_price``,
``entry_date`` and ``peak_price`` (optional ``entry_score``, ``entry_rank``). The backtest and
suggest mode use the same structure. The input is never mutated; the ratcheted copy is
returned as ``EvaluationResult.holdings``.

No lookahead: ``data.closes`` and ``data.index_close`` are sliced to ``<= as_of`` here, so rows
after the signal date can never influence the result.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from core import blocks
from core.blocks.base import BEAR, BULL, ExitContext

BUY, SELL, HOLD = "BUY", "SELL", "HOLD"


@dataclass(frozen=True)
class Holding:
    """One open position (same structure for the backtest and for suggest mode)."""

    qty: int
    entry_price: float
    entry_date: pd.Timestamp
    peak_price: float
    entry_score: float = float("nan")
    entry_rank: Optional[int] = None


@dataclass(frozen=True)
class TradeIntent:
    """One intended action on one symbol. ``ref_price`` is the as_of close.

    ``qty``: held quantity for SELL/HOLD; target quantity for BUY (``None`` when the caller
    gave no cash). ``target_weight``: 1/n_hold for BUY, 0 for SELL, current weight for HOLD
    (``None`` when no cash was given). ``rank``: eligible-pool rank (exit rank for held stocks;
    ``None`` if not scored).
    """

    symbol: str
    action: str
    reason: str
    rank: Optional[int]
    score: float
    ref_price: float
    qty: Optional[int]
    target_weight: Optional[float]
    entry_price: Optional[float] = None
    entry_date: Optional[pd.Timestamp] = None
    peak_price: Optional[float] = None
    pnl_pct: Optional[float] = None
    allocation: Optional[float] = None  # BUY only: value per new slot (same for all buys)


@dataclass
class EvaluationResult:
    as_of: pd.Timestamp
    regime: Optional[str]
    trades: List[TradeIntent]
    holdings: Dict[str, Holding]          # input holdings with ratcheted peaks
    table: pd.DataFrame                   # evaluate_universe table (all scored stocks)
    prices: Dict[str, float]              # marked price of every held symbol
    allocation: Optional[float]
    warnings: List[str] = field(default_factory=list)

    def by_action(self, action: str) -> List[TradeIntent]:
        return [t for t in self.trades if t.action == action]

    def trades_frame(self) -> pd.DataFrame:
        cols = [f for f in TradeIntent.__dataclass_fields__]
        if not self.trades:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([asdict(t) for t in self.trades], columns=cols)


def to_holding(obj: Any) -> Holding:
    """Accept a ``Holding`` or a plain dict with the documented keys."""
    if isinstance(obj, Holding):
        return obj
    if not isinstance(obj, Mapping):
        raise TypeError(f"holding must be a Holding or dict, got {type(obj).__name__}")
    missing = [k for k in ("qty", "entry_price", "entry_date", "peak_price") if k not in obj]
    if missing:
        raise ValueError(f"holding is missing key(s) {missing}")
    return Holding(
        qty=int(obj["qty"]),
        entry_price=float(obj["entry_price"]),
        entry_date=pd.Timestamp(obj["entry_date"]),
        peak_price=float(obj["peak_price"]),
        entry_score=float(obj.get("entry_score", float("nan"))),
        entry_rank=obj.get("entry_rank"),
    )


def rank_exit_limit(strategy) -> int:
    """Entry rank limit: ``rank_exit`` of the strategy's rotation exit, else ``n_hold``."""
    for spec in strategy.exits:
        if spec.name == "rank_rotation":
            return int(spec.params["rank_exit"])
    return int(strategy.capital.n_hold)


def ordered_exit_specs(strategy) -> List[tuple]:
    """Exit specs in YAML order; adds ``regime_exit`` before rotation when regime exit_all is on."""
    specs = [(s.name, dict(s.params)) for s in strategy.exits]
    reg = strategy.regime
    if reg is not None and reg.exit_all and not any(n == "regime_exit" for n, _ in specs):
        pos = next((i for i, (n, _) in enumerate(specs) if n == "rank_rotation"), len(specs))
        specs.insert(pos, ("regime_exit", {}))
    return specs


def last_close(closes: pd.DataFrame, symbol: str) -> float:
    """Last non-NaN close of ``symbol`` in ``closes`` (already sliced to <= as_of); NaN if none."""
    if symbol not in closes.columns:
        return float("nan")
    col = closes[symbol].dropna()
    return float(col.iloc[-1]) if len(col) else float("nan")


def evaluate(strategy, as_of, holdings: Mapping[str, Any], data, cash: Optional[float] = None) -> EvaluationResult:
    """Evaluate ``strategy`` on signal date ``as_of`` for the given ``holdings``. See module docstring."""
    as_of = pd.Timestamp(as_of).normalize()
    n_hold = int(strategy.capital.n_hold)
    warnings: List[str] = []

    closes = data.closes.loc[data.closes.index <= as_of]
    index_close = None
    if data.index_close is not None:
        index_close = data.index_close.loc[data.index_close.index <= as_of]
    if strategy.regime is not None and (index_close is None or len(index_close) == 0):
        raise ValueError(
            f"strategy '{strategy.name}' has a regime section but the price data has no "
            f"index closes ({strategy.benchmark}) up to {as_of.date()}"
        )

    # Steps 2-3: mark to market, ratchet peaks.
    held: Dict[str, Holding] = {}
    prices: Dict[str, float] = {}
    for sym, raw in holdings.items():
        h = to_holding(raw)
        px = last_close(closes, sym)
        if np.isnan(px):
            warnings.append(f"{sym}: no close on or before {as_of.date()}; marked at entry price")
            px = h.entry_price
        prices[sym] = px
        held[sym] = replace(h, peak_price=max(h.peak_price, px))

    # Steps 4-6: regime, score, filters, ranks.
    regime_spec = None
    if strategy.regime is not None:
        regime_spec = {"block": strategy.regime.block, "params": dict(strategy.regime.params)}
    ev = blocks.evaluate_universe(
        closes,
        as_of,
        score={"block": strategy.score.name, "params": dict(strategy.score.params)},
        entry_filters=[{"block": f.name, "params": dict(f.params)} for f in strategy.entry_filters],
        index_close=index_close,
        regime=regime_spec,
    )
    regime = ev.regime
    table = ev.table
    ctx_regime = regime if regime is not None else BULL

    # Step 7: ordered exits.
    exit_specs = ordered_exit_specs(strategy)
    sells: Dict[str, str] = {}
    exit_ranks: Dict[str, Optional[int]] = {}
    for sym, h in held.items():
        er = ev.exit_rank(sym)
        exit_ranks[sym] = er
        ctx = ExitContext(
            price=prices[sym], entry_price=h.entry_price, peak_price=h.peak_price,
            regime=ctx_regime, exit_rank=er,
        )
        reason = blocks.first_exit(ctx, exit_specs)
        if reason:
            sells[sym] = reason

    kept = [s for s in held if s not in sells]
    proceeds = sum(held[s].qty * prices[s] for s in sells)
    kept_value = sum(held[s].qty * prices[s] for s in kept)

    # Step 8: entries.
    allocation: Optional[float] = None
    cash_left: Optional[float] = None
    if cash is not None:
        cash_left = float(cash) + proceeds
        allocation = (kept_value + cash_left) / float(n_hold)
    total_value = (kept_value + proceeds + float(cash)) if cash is not None else None

    buys: List[TradeIntent] = []
    skip_entries = regime == BEAR and strategy.regime is not None and strategy.regime.skip_entries
    if not skip_entries and len(table):
        limit = rank_exit_limit(strategy)
        n_held = len(kept)
        for sym in ev.eligible():
            if n_held >= n_hold:
                break
            row = table.loc[sym]
            if sym in held or int(row["eligible_rank"]) > limit or not bool(row["real_close_today"]):
                continue
            px = float(row["price"])
            qty: Optional[int] = None
            if cash_left is not None:
                qty = int(math.floor(allocation / px))
                cost = qty * px
                if qty < 1 or cost > cash_left:
                    continue
                cash_left -= cost
            n_held += 1
            buys.append(TradeIntent(
                symbol=sym, action=BUY, reason="Entry", rank=int(row["eligible_rank"]),
                score=float(row["score"]), ref_price=px, qty=qty,
                target_weight=1.0 / n_hold, allocation=allocation,
            ))

    trades: List[TradeIntent] = []
    for sym, h in held.items():
        px = prices[sym]
        row_score = float(table.at[sym, "score"]) if sym in table.index else float("nan")
        weight = None
        if sym in sells:
            weight = 0.0
        elif total_value:
            weight = h.qty * px / total_value
        trades.append(TradeIntent(
            symbol=sym,
            action=SELL if sym in sells else HOLD,
            reason=sells.get(sym, "Hold"),
            rank=exit_ranks[sym], score=row_score, ref_price=px, qty=h.qty,
            target_weight=weight, entry_price=h.entry_price, entry_date=h.entry_date,
            peak_price=h.peak_price, pnl_pct=(px / h.entry_price - 1.0) * 100.0,
        ))
    trades.extend(buys)

    return EvaluationResult(
        as_of=as_of, regime=regime, trades=trades, holdings=held, table=table,
        prices=prices, allocation=allocation, warnings=warnings,
    )
