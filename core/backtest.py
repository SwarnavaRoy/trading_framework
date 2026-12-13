"""Backtest simulator: turns ``engine.evaluate`` trade lists into simulated fills.

``run_backtest(strategy, data, ...) -> BacktestResult`` loops over the rebalance schedule
(``core.schedule.generate_schedule`` on ``data.calendar``). On each signal date it

1. accrues interest on cash (V1 step 1),
2. calls ``engine.evaluate`` with the current holdings and cash (steps 2-8 of the V3 sequence),
3. simulates the fills of the resulting trade list on the fill date,
4. records realised trades, a snapshot, and the new state for the daily equity series.

Fill model (``strategy.execution.fill``, overridable with ``fill=``)
--------------------------------------------------------------------
* ``next_open``  fill at the OPEN of the next trading day (``ScheduleItem.fill_date``).
  If the open is missing/NaN/non-positive the fill falls back to that day's close
  (``fill_note = "open_missing_used_close"``), then to the last close on or before that day
  (``"no_bar_used_last_close"``). A BUY in a symbol with no bar at all on the fill date is
  skipped with a warning.
* ``same_close`` fill at the signal-date close (V1 parity mode); no pending trades exist.

Last signal: when it has no fill date yet (or the fill date is after ``end``) nothing is
executed; the intended SELL/BUY actions are returned in ``BacktestResult.pending``.

Costs (``strategy.costs``, all default 0.0, percent as a fraction of traded value, PER SIDE)
-------------------------------------------------------------------------------------------
* ``slippage_pct`` worsens the price: BUY pays ``fill * (1 + s)``, SELL gets ``fill * (1 - s)``.
* ``brokerage_pct + stt_pct + other_pct`` is charged on the traded value (after slippage) on
  BOTH buys and sells (``fee_rate``). BUY outlay = ``qty * px_eff * (1 + fee_rate)``;
  SELL proceeds = ``qty * px_eff * (1 - fee_rate)``.
* Entry sizing includes the costs: ``qty = floor(allocation / (px_eff * (1 + fee_rate)))``.
* ``entry_price`` / ``exit_price`` in the trade log are the effective (post-slippage) prices;
  stops are measured against ``entry_price``. ``costs_paid`` = fees + slippage on both sides.

V1 conventions replicated (``N500_Momentum_V1.py`` lines 318-506, 531-579)
--------------------------------------------------------------------------
* Interest: ``cash += cash * cash_rate / 365 * calendar_days_since_previous_event``, applied
  at every event date (signal date and, for ``next_open``, also the fill date); the first
  event accrues nothing. With ``same_close`` there is one event per rebalance, exactly V1.
* Sizing base: ``allocation = (value of the positions kept + cash after sales) / n_hold``,
  fixed once per rebalance after exits and before entries, kept positions valued at the
  fill price (``same_close``: the rebalance close, as V1; ``next_open``: the fill-day open).
  Positions are never topped up.
* Peak ratchet at signal dates only (engine) and set to the entry price on entry.
* Daily equity (V1 lines 543-579): holdings valued at the forward-filled close of every
  trading day, unfilled prices count as 0, and cash is a STEP function that changes only
  at events (V1 does not accrue interest between rebalances in the daily series).
  The benchmark series is forward/back-filled onto the same dates and normalised to 100
  at the first date.

``daily_stop_check`` (checking SL/trail on every close between rebalances) is DEFERRED: it
would add an intra-period event loop and interact with fills and the equity series. Stops
are checked on rebalance dates only, as in V1.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core import engine
from core.engine import BUY, SELL, Holding
from core.schedule import generate_schedule

TRADE_COLUMNS = [
    "trade_id", "symbol", "category", "entry_signal_date", "entry_date", "exit_signal_date",
    "exit_date", "entry_price", "exit_price", "qty", "cost", "proceeds", "pnl_inr", "pnl_pct",
    "hold_days", "peak_price", "exit_reason", "momentum_score_at_entry", "rank_at_entry",
    "entry_costs", "exit_costs", "costs_paid", "fill_note",
]
SNAPSHOT_COLUMNS = [
    "signal_date", "fill_date", "regime", "n_held", "cash", "holdings_value", "portfolio_value",
    "holdings", "exits", "entries", "n_pending", "pending",
]
PENDING_COLUMNS = [
    "signal_date", "symbol", "action", "reason", "rank", "score", "ref_price", "qty", "status",
]
EQUITY_COLUMNS = [
    "date", "portfolio_value", "cash", "n_held", "peak", "dd_pct", "norm_port", "bm_close", "norm_bm",
]
OPEN_COLUMNS = [
    "symbol", "category", "entry_date", "entry_price", "current_price", "qty", "cost",
    "current_value", "unrealised_pnl_inr", "unrealised_pnl_pct", "hold_days",
]


class BacktestError(ValueError):
    """The backtest cannot run (no data, no calendar)."""


@dataclass
class Decision:
    """What the backtest fed to ``engine.evaluate`` and what it got back (``keep_decisions=True``)."""

    signal_date: pd.Timestamp
    fill_date: Optional[pd.Timestamp]
    holdings_before: Dict[str, Holding]
    cash_before: float
    evaluation: engine.EvaluationResult


@dataclass
class BacktestResult:
    strategy_name: str
    fill_mode: str
    start: Optional[pd.Timestamp]
    end: Optional[pd.Timestamp]
    initial_capital: float
    trades: pd.DataFrame
    snapshots: pd.DataFrame
    equity_daily: pd.DataFrame
    pending: pd.DataFrame
    open_positions: pd.DataFrame
    warnings: List[str] = field(default_factory=list)
    decisions: List[Decision] = field(default_factory=list)

    @property
    def final_value(self) -> float:
        if self.equity_daily.empty:
            return self.initial_capital
        return float(self.equity_daily["portfolio_value"].iloc[-1])

    def summary(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy_name,
            "fill": self.fill_mode,
            "first_signal": None if self.snapshots.empty else str(self.snapshots["signal_date"].iloc[0].date()),
            "last_signal": None if self.snapshots.empty else str(self.snapshots["signal_date"].iloc[-1].date()),
            "rebalances": int(len(self.snapshots)),
            "closed_trades": int(len(self.trades)),
            "open_positions": int(len(self.open_positions)),
            "pending_actions": int(len(self.pending)),
            "initial_capital": self.initial_capital,
            "final_value": self.final_value,
            "total_costs_paid": float(self.trades["costs_paid"].sum()) if len(self.trades) else 0.0,
            "warnings": len(self.warnings),
        }


def _ts(value) -> Optional[pd.Timestamp]:
    return None if value is None else pd.Timestamp(value).normalize()


def run_backtest(
    strategy,
    data,
    start=None,
    end=None,
    fill: Optional[str] = None,
    keep_decisions: bool = False,
) -> BacktestResult:
    """Simulate ``strategy`` on ``data`` (a ``core.pricedata.PriceData``). See module docstring."""
    fill_mode = fill or strategy.execution.fill
    if fill_mode not in ("next_open", "same_close"):
        raise ValueError(f"fill must be 'next_open' or 'same_close', got {fill_mode!r}")
    same_close = fill_mode == "same_close"
    start_ts = _ts(start if start is not None else strategy.start_date)
    end_ts = _ts(end if end is not None else strategy.end_date)

    closes = data.closes
    if closes is None or closes.shape[1] == 0 or len(closes) == 0:
        raise BacktestError("no price data for the strategy universe (run 'data update' first)")
    cal = data.calendar
    if cal is None or len(cal) == 0:
        raise BacktestError("price data has an empty trading calendar")

    capital = strategy.capital
    n_hold = int(capital.n_hold)
    initial = float(capital.initial_capital)
    costs = strategy.costs
    slip = float(costs.slippage_pct)
    fee_rate = float(costs.brokerage_pct + costs.stt_pct + costs.other_pct)
    rate = float(strategy.cash_rate)
    meta = dict(getattr(data, "meta", {}) or {})
    opens = getattr(data, "opens", None)

    warnings: List[str] = []
    schedule = generate_schedule(
        cal, frequency=strategy.schedule.frequency, weekday=strategy.schedule.weekday,
        anchor=strategy.schedule.anchor, start=start_ts, end=end_ts,
    )
    if not schedule:
        warnings.append("no rebalance dates fall inside the requested window")
        return _empty_result(strategy, fill_mode, start_ts, end_ts, initial, warnings)

    min_hist = strategy.score.params.get("min_history")
    if min_hist is not None:
        rows_before = int((closes.index < schedule[0].signal_date).sum())
        if rows_before < int(min_hist):
            warnings.append(
                f"only {rows_before} price rows before the first signal date "
                f"{schedule[0].signal_date.date()}; the score needs min_history={min_hist}, so "
                f"stocks are not scored until enough history exists (load >= {min_hist} rows of warm-up)"
            )

    ff = closes.ffill()
    ff = ff.reindex(ff.index.union(cal)).ffill()
    ff_index = ff.index
    ff_cols = {c: i for i, c in enumerate(ff.columns)}
    ff_vals = ff.to_numpy(dtype=float)

    def last_close_on(sym: str, date: pd.Timestamp) -> float:
        i = ff_cols.get(sym)
        if i is None:
            return float("nan")
        pos = int(ff_index.searchsorted(date, side="right")) - 1
        return float(ff_vals[pos, i]) if pos >= 0 else float("nan")

    def fill_price(sym: str, date: pd.Timestamp, ref: float):
        """(price, note) for a next_open fill of ``sym`` on ``date``."""
        if opens is not None and sym in opens.columns and date in opens.index:
            o = opens.at[date, sym]
            if pd.notna(o) and o > 0:
                return float(o), ""
        if sym in closes.columns and date in closes.index:
            c = closes.at[date, sym]
            if pd.notna(c) and c > 0:
                return float(c), "open_missing_used_close"
        last = last_close_on(sym, date)
        if not np.isnan(last) and last > 0:
            return last, "no_bar_used_last_close"
        return float(ref), "used_signal_close"

    # ------------------------------------------------------------- state ---
    cash = initial
    last_cash_date: Optional[pd.Timestamp] = None
    holdings: Dict[str, Holding] = {}
    entry_info: Dict[str, Dict[str, Any]] = {}
    trades: List[Dict[str, Any]] = []
    snapshots: List[Dict[str, Any]] = []
    pending_rows: List[Dict[str, Any]] = []
    decisions: List[Decision] = []
    states: List[tuple] = [(schedule[0].signal_date, {}, initial)]
    trade_id = 1

    def accrue(date: pd.Timestamp) -> None:
        nonlocal cash, last_cash_date
        if last_cash_date is not None:
            cash += cash * (rate / 365.0) * (date - last_cash_date).days
        last_cash_date = date

    for item in schedule:
        sd = item.signal_date
        fd = sd if same_close else item.fill_date
        accrue(sd)
        before = dict(holdings)
        cash_before = cash
        ev = engine.evaluate(strategy, sd, holdings, data, cash=cash)
        warnings.extend(ev.warnings)
        holdings = dict(ev.holdings)  # ratcheted peaks
        if keep_decisions:
            decisions.append(Decision(sd, fd, before, cash_before, ev))

        is_pending = fd is None or (end_ts is not None and fd > end_ts)
        if is_pending:
            actionable = [t for t in ev.trades if t.action in (BUY, SELL)]
            for t in actionable:
                pending_rows.append({
                    "signal_date": sd, "symbol": t.symbol, "action": t.action, "reason": t.reason,
                    "rank": t.rank, "score": t.score, "ref_price": t.ref_price, "qty": t.qty,
                    "status": "pending",
                })
            held_val = sum(h.qty * last_close_on(s, sd) for s, h in holdings.items())
            snapshots.append(_snapshot(sd, None, ev.regime, holdings, cash, held_val, [], [], len(actionable), actionable))
            continue

        if fd != sd:
            accrue(fd)

        exits_done: List[str] = []
        entries_done: List[str] = []

        # ---- sells
        for t in ev.by_action(SELL):
            sym = t.symbol
            h = holdings[sym]
            if same_close:
                fpx, note = t.ref_price, ""
            else:
                fpx, note = fill_price(sym, fd, t.ref_price)
            px_eff = fpx * (1.0 - slip)
            gross = h.qty * px_eff
            fee = gross * fee_rate
            proceeds = gross - fee
            info = entry_info.pop(sym, {})
            entry_costs = info.get("entry_costs", 0.0)
            exit_costs = fee + h.qty * fpx * slip
            cost = info.get("outlay", h.qty * h.entry_price)
            trades.append({
                "trade_id": trade_id, "symbol": sym, "category": meta.get(sym, "Unknown"),
                "entry_signal_date": info.get("signal_date"), "entry_date": h.entry_date,
                "exit_signal_date": sd, "exit_date": fd, "entry_price": h.entry_price,
                "exit_price": px_eff, "qty": h.qty, "cost": cost, "proceeds": proceeds,
                "pnl_inr": proceeds - cost, "pnl_pct": (proceeds / cost - 1.0) * 100.0 if cost else float("nan"),
                "hold_days": (fd - h.entry_date).days, "peak_price": h.peak_price,
                "exit_reason": t.reason, "momentum_score_at_entry": h.entry_score,
                "rank_at_entry": h.entry_rank, "entry_costs": entry_costs, "exit_costs": exit_costs,
                "costs_paid": entry_costs + exit_costs,
                "fill_note": ";".join(n for n in (info.get("note", ""), note) if n),
            })
            trade_id += 1
            cash += proceeds
            exits_done.append(sym)
            del holdings[sym]

        # ---- entries (allocation fixed once, after exits)
        buys = ev.by_action(BUY)
        if buys:
            if same_close:
                kept_val = sum(h.qty * ev.prices[s] for s, h in holdings.items())
            else:
                kept_val = sum(h.qty * fill_price(s, fd, ev.prices[s])[0] for s, h in holdings.items())
            allocation = (kept_val + cash) / float(n_hold)
            for t in buys:
                if len(holdings) >= n_hold:
                    break
                sym = t.symbol
                if same_close:
                    fpx, note = t.ref_price, ""
                else:
                    fpx, note = fill_price(sym, fd, t.ref_price)
                    if note in ("no_bar_used_last_close", "used_signal_close"):
                        warnings.append(f"{fd.date()} BUY {sym} skipped: no bar on the fill date")
                        continue
                px_eff = fpx * (1.0 + slip)
                unit = px_eff * (1.0 + fee_rate)
                qty = int(math.floor(allocation / unit))
                outlay = qty * unit
                if qty < 1 or outlay > cash:
                    warnings.append(f"{fd.date()} BUY {sym} skipped: qty={qty}, outlay {outlay:,.2f} vs cash {cash:,.2f}")
                    continue
                cash -= outlay
                fee = qty * px_eff * fee_rate
                holdings[sym] = Holding(
                    qty=qty, entry_price=px_eff, entry_date=fd, peak_price=px_eff,
                    entry_score=t.score, entry_rank=t.rank,
                )
                entry_info[sym] = {
                    "signal_date": sd, "outlay": outlay, "note": note,
                    "entry_costs": fee + qty * fpx * slip,
                }
                entries_done.append(sym)

        held_val = sum(h.qty * last_close_on(s, fd) for s, h in holdings.items())
        snapshots.append(_snapshot(sd, fd, ev.regime, holdings, cash, held_val, exits_done, entries_done, 0, []))
        states.append((fd, {s: h.qty for s, h in holdings.items()}, cash))

    # ------------------------------------------------------ daily equity ---
    last_date = cal[cal <= end_ts][-1] if end_ts is not None and (cal <= end_ts).any() else cal[-1]
    days = cal[(cal >= states[0][0]) & (cal <= last_date)]
    equity = _daily_equity(states, days, ff, initial, data.index_close)

    # ------------------------------------------------- open positions ---
    open_rows = []
    for sym, h in holdings.items():
        cur = last_close_on(sym, last_date)
        cost = entry_info.get(sym, {}).get("outlay", h.qty * h.entry_price)
        open_rows.append({
            "symbol": sym, "category": meta.get(sym, "Unknown"), "entry_date": h.entry_date,
            "entry_price": h.entry_price, "current_price": cur, "qty": h.qty, "cost": cost,
            "current_value": h.qty * cur, "unrealised_pnl_inr": h.qty * cur - cost,
            "unrealised_pnl_pct": (cur / h.entry_price - 1.0) * 100.0,
            "hold_days": (last_date - h.entry_date).days,
        })

    return BacktestResult(
        strategy_name=strategy.name, fill_mode=fill_mode, start=start_ts, end=end_ts,
        initial_capital=initial,
        trades=pd.DataFrame(trades, columns=TRADE_COLUMNS),
        snapshots=pd.DataFrame(snapshots, columns=SNAPSHOT_COLUMNS),
        equity_daily=equity,
        pending=pd.DataFrame(pending_rows, columns=PENDING_COLUMNS),
        open_positions=pd.DataFrame(open_rows, columns=OPEN_COLUMNS),
        warnings=warnings, decisions=decisions,
    )


def _snapshot(sd, fd, regime, holdings, cash, held_val, exits, entries, n_pending, pending_trades):
    return {
        "signal_date": sd, "fill_date": fd, "regime": regime, "n_held": len(holdings),
        "cash": cash, "holdings_value": held_val, "portfolio_value": held_val + cash,
        "holdings": ", ".join(holdings.keys()), "exits": ", ".join(exits),
        "entries": ", ".join(entries), "n_pending": n_pending,
        "pending": ", ".join(f"{t.action} {t.symbol}" for t in pending_trades),
    }


def _daily_equity(states, days, ff, initial, index_close) -> pd.DataFrame:
    """V1-style daily series: holdings at forward-filled close, cash fixed between events."""
    # one state per date (the last one wins)
    uniq: Dict[pd.Timestamp, tuple] = {}
    for d, qtys, c in states:
        uniq[d] = (d, qtys, c)
    ordered = [uniq[d] for d in sorted(uniq)]
    rows = []
    for i, (d, qtys, c) in enumerate(ordered):
        nxt = ordered[i + 1][0] if i + 1 < len(ordered) else None
        seg = days[(days >= d) & ((days < nxt) if nxt is not None else True)]
        if len(seg) == 0:
            continue
        if qtys:
            syms = [s for s in qtys if s in ff.columns]
            q = np.array([qtys[s] for s in syms], dtype=float)
            hv = ff.loc[seg, syms].fillna(0.0).to_numpy() @ q
        else:
            hv = np.zeros(len(seg))
        for day, v in zip(seg, hv):
            rows.append({"date": day, "portfolio_value": float(v) + c, "cash": c, "n_held": len(qtys)})
    eq = pd.DataFrame(rows, columns=["date", "portfolio_value", "cash", "n_held"])
    if eq.empty:
        return pd.DataFrame(columns=EQUITY_COLUMNS)
    eq = eq.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    eq["peak"] = eq["portfolio_value"].cummax()
    eq["dd_pct"] = (eq["portfolio_value"] - eq["peak"]) / eq["peak"] * 100.0
    eq["norm_port"] = eq["portfolio_value"] / initial * 100.0
    if index_close is not None and len(index_close):
        bm = index_close.reindex(index_close.index.union(eq["date"])).ffill().bfill().reindex(eq["date"])
        eq["bm_close"] = bm.to_numpy()
        eq["norm_bm"] = eq["bm_close"] / eq["bm_close"].iloc[0] * 100.0
    else:
        eq["bm_close"] = np.nan
        eq["norm_bm"] = np.nan
    return eq[EQUITY_COLUMNS]


def _empty_result(strategy, fill_mode, start, end, initial, warnings) -> BacktestResult:
    return BacktestResult(
        strategy_name=strategy.name, fill_mode=fill_mode, start=start, end=end, initial_capital=initial,
        trades=pd.DataFrame(columns=TRADE_COLUMNS), snapshots=pd.DataFrame(columns=SNAPSHOT_COLUMNS),
        equity_daily=pd.DataFrame(columns=EQUITY_COLUMNS), pending=pd.DataFrame(columns=PENDING_COLUMNS),
        open_positions=pd.DataFrame(columns=OPEN_COLUMNS), warnings=warnings,
    )


# ------------------------------------------------------------------ output ---

def save_result(result: BacktestResult, strategy, out_dir, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
    """Write raw results into ``out_dir`` (created; an existing non-empty folder is an error).

    Files: ``trades.csv``, ``snapshots.csv``, ``equity_daily.csv``, ``pending.csv``,
    ``open_positions.csv``, ``strategy.yaml`` (copy of the source YAML, or the serialised
    strategy) and ``run_meta.json`` (settings, summary, warnings, wall-clock timestamp).
    """
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"run folder already exists and is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    result.trades.to_csv(out / "trades.csv", index=False)
    result.snapshots.to_csv(out / "snapshots.csv", index=False)
    result.equity_daily.to_csv(out / "equity_daily.csv", index=False)
    result.pending.to_csv(out / "pending.csv", index=False)
    result.open_positions.to_csv(out / "open_positions.csv", index=False)

    src = getattr(strategy, "source_path", None)
    if src is not None and Path(src).is_file():
        (out / "strategy.yaml").write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")
    else:
        import yaml

        (out / "strategy.yaml").write_text(
            yaml.safe_dump(strategy.to_dict(), sort_keys=False), encoding="utf-8")

    meta: Dict[str, Any] = {
        "strategy": strategy.name,
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "fill": result.fill_mode,
        "start": None if result.start is None else str(result.start.date()),
        "end": None if result.end is None else str(result.end.date()),
        "costs": strategy.to_dict()["costs"],
        "cash_rate": strategy.cash_rate,
        "summary": result.summary(),
        "warnings": result.warnings,
    }
    if extra_meta:
        meta.update(extra_meta)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out
