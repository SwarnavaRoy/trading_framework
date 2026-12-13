"""Suggest mode: turn the user's actual holdings + the latest stored data into BUY / SELL / HOLD rows.

``suggest(strategy, data, holdings, cash, as_of=None) -> SuggestionReport`` calls the SAME
``core.engine.evaluate`` that the backtest uses (no rebalance logic is duplicated here) and then
only decorates its trade list: reasons, ranks, whole-share quantities (from the engine's sizing),
approximate values, P&L of held names, distance to the stop and trail levels, warnings and costs.

Warnings (all non-fatal, the suggestion is still computed; ``report.exit_code`` is then 2):

* stale data: the last stored trading day is older than the previous business day (relative to
  ``today``). Not checked for a historical ``as_of`` (a date before the last stored day).
  Exchange holidays are not known, so a holiday can trigger a harmless warning.
* off-schedule: ``as_of`` is not a scheduled signal date for the strategy's schedule. The report is
  then labelled ``OFF-SCHEDULE / PREVIEW``.
* ``fill: same_close`` is a backtest parity setting; real orders cannot trade at a close that has
  already been used to compute the signal.
* held / candidate symbols whose last price is older than ``as_of`` or missing, and recent
  data-quality issues (``core.data.quality``) when a ``store`` is passed.

Sizing mirrors the backtest (``core.backtest``): ``allocation = (kept value + cash incl. sale
proceeds) / n_hold`` fixed once, ``qty = floor(allocation / price)``, a candidate is skipped when
``qty < 1`` or the cash does not cover it. With zero costs the quantities are exactly the engine's
(this is the suggest-equivalence test). With ``strategy.costs`` set, BUY quantities are re-sized
with the fee and slippage included, like the backtest does at fill time; the fill is at a price
you do not know yet (next open), so every quantity is an ESTIMATE at the ``as_of`` close.

Outputs: ``to_text()``, ``to_html()`` (self-contained, all dynamic text escaped) and
``to_alert_text()`` (short, for Telegram / email); ``save()`` writes ``suggestions.csv``,
``suggestion.html``, ``suggestion.txt`` and ``meta.json`` (no secrets) to
``runs/suggest_<strategy>_<signal_date>_<timestamp>/``.

Stop distances: ``sl_dist_pct`` / ``trail_dist_pct`` are the percent the price can still FALL
from the reference price before the stop fires (<= 0 means the stop is already breached).
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from core import blocks, engine, paths
from core.engine import BUY, HOLD, SELL
from core.schedule import is_rebalance_day, next_rebalance

REASON_LABELS = {"Entry": "New entry", "Hold": "Hold", "SL": "SL", "Trail": "Trail",
                 "Regime": "Regime", "Rotation": "Rotation"}
ACTION_ORDER = {SELL: 0, BUY: 1, HOLD: 2}
ROW_COLUMNS = ["symbol", "action", "reason", "rank", "ref_price", "qty", "value", "pnl_pct",
               "entry_price", "peak_price", "sl_level", "trail_level", "sl_dist_pct",
               "trail_dist_pct", "est_cost", "note"]

NEXT_OPEN_NOTE = ("Place orders on the NEXT trading day at the open (fill = next_open). "
                  "Quantities are estimated at the signal-day close; the real open price will differ.")
SAME_CLOSE_WARNING = ("fill = same_close is a backtest PARITY setting: it assumes you trade at the "
                      "close that produced the signal, which you cannot do. Use next_open for real orders.")
ZERO_COST_NOTE = "Costs: strategy.costs are all zero (default), so estimated costs are 0. Set them in the YAML for realistic numbers."


class SuggestError(ValueError):
    """Suggestions cannot be computed (no data, as_of after the data, ...)."""


@dataclass
class SuggestionRow:
    symbol: str
    action: str
    reason: str
    rank: Optional[int]
    ref_price: float
    qty: Optional[int]
    value: Optional[float]
    pnl_pct: Optional[float] = None
    entry_price: Optional[float] = None
    peak_price: Optional[float] = None
    sl_level: Optional[float] = None
    trail_level: Optional[float] = None
    sl_dist_pct: Optional[float] = None
    trail_dist_pct: Optional[float] = None
    est_cost: float = 0.0
    note: str = ""


@dataclass
class SuggestionReport:
    strategy_name: str
    as_of: pd.Timestamp
    generated_at: datetime
    rows: List[SuggestionRow]
    regime: Optional[str]
    index_symbol: Optional[str]
    index_close: Optional[float]
    index_dma: Optional[float]
    dma_period: Optional[int]
    cash: float
    holdings_value: float
    portfolio_value: float
    allocation: Optional[float]
    fill_mode: str
    order_note: str
    scheduled: bool
    next_signal: Optional[pd.Timestamp]
    historical: bool
    stale: bool
    last_data_date: Optional[pd.Timestamp]
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)  # informational, do not change the exit code
    data_quality: List[str] = field(default_factory=list)
    fee_rate: float = 0.0
    slippage: float = 0.0
    est_costs: float = 0.0
    schedule_text: str = ""
    report_dir: Optional[Path] = None
    evaluation: Any = None  # core.engine.EvaluationResult (not serialised)

    # ------------------------------------------------------------ views ---
    @property
    def off_schedule(self) -> bool:
        return not self.scheduled

    @property
    def zero_costs(self) -> bool:
        return self.fee_rate == 0.0 and self.slippage == 0.0

    @property
    def exit_code(self) -> int:
        """0 = clean, 2 = ran with warnings (stale data, off-schedule, parity setting, ...)."""
        return 2 if self.warnings else 0

    @property
    def label(self) -> str:
        parts = []
        if self.off_schedule:
            parts.append("OFF-SCHEDULE / PREVIEW")
        if self.historical:
            parts.append("HISTORICAL AS-OF")
        return " | ".join(parts)

    def counts(self) -> Dict[str, int]:
        out = {BUY: 0, SELL: 0, HOLD: 0}
        for r in self.rows:
            out[r.action] += 1
        return out

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.rows], columns=ROW_COLUMNS)

    def to_meta(self) -> Dict[str, Any]:
        """JSON-safe summary (no secrets, no absolute paths)."""
        return {
            "strategy": self.strategy_name,
            "signal_date": _d(self.as_of),
            "generated_at": self.generated_at.strftime("%Y-%m-%d %H:%M:%S"),
            "label": self.label,
            "scheduled": self.scheduled,
            "historical": self.historical,
            "stale": self.stale,
            "last_data_date": _d(self.last_data_date),
            "next_signal": _d(self.next_signal),
            "fill_mode": self.fill_mode,
            "regime": self.regime,
            "index_symbol": self.index_symbol,
            "index_close": _f(self.index_close),
            "index_dma": _f(self.index_dma),
            "dma_period": self.dma_period,
            "cash": _f(self.cash),
            "holdings_value": _f(self.holdings_value),
            "portfolio_value": _f(self.portfolio_value),
            "allocation": _f(self.allocation),
            "counts": self.counts(),
            "fee_rate": self.fee_rate,
            "slippage": self.slippage,
            "estimated_costs": _f(self.est_costs),
            "warnings": list(self.warnings),
            "notes": list(self.notes),
            "data_quality": list(self.data_quality),
            "exit_code": self.exit_code,
        }

    # ------------------------------------------------------------- text ---
    def to_text(self) -> str:
        c = self.counts()
        lines = [f"SUGGESTIONS  {self.strategy_name}  signal date {_d(self.as_of)}"]
        if self.label:
            lines.append(f"*** {self.label} ***")
        lines.append(f"Generated {self.generated_at:%Y-%m-%d %H:%M}; data up to {_d(self.last_data_date)}; "
                     f"next scheduled signal {_d(self.next_signal)} ({self.schedule_text})")
        lines.append("")
        regime = self.regime if self.regime else "n/a (no regime filter)"
        line = f"Regime: {regime}"
        if self.index_close is not None and self.index_dma is not None:
            rel = "above" if self.index_close > self.index_dma else "at/below"
            line += f"   {self.index_symbol} {self.index_close:,.2f} is {rel} its {self.dma_period}-DMA {self.index_dma:,.2f}"
        lines.append(line)
        lines.append(f"Cash {_money(self.cash)}   Holdings {_money(self.holdings_value)}   "
                     f"Portfolio {_money(self.portfolio_value)}   Allocation/new slot {_money(self.allocation)}")
        lines.append(f"Actions: {c[BUY]} BUY, {c[SELL]} SELL, {c[HOLD]} HOLD")
        lines.append("")
        header = (f"{'Action':<7}{'Symbol':<14}{'Reason':<11}{'Rank':>5}{'RefPx':>11}{'Qty':>8}"
                  f"{'Value':>14}{'P&L%':>8}{'SLdist%':>9}{'Trail%':>8}")
        lines.append(header)
        lines.append("-" * len(header))
        for r in self.rows:
            lines.append(f"{r.action:<7}{r.symbol:<14}{r.reason:<11}{_int(r.rank):>5}{r.ref_price:>11,.2f}"
                         f"{_int(r.qty):>8}{_money(r.value):>14}{_pct(r.pnl_pct):>8}"
                         f"{_pct(r.sl_dist_pct):>9}{_pct(r.trail_dist_pct):>8}")
            if r.note:
                lines.append(f"        note: {r.note}")
        if not self.rows:
            lines.append("(no positions and no entries)")
        lines.append("")
        lines.append("SLdist% / Trail% = % the price can still fall before that stop fires (<= 0: breached).")
        lines.append(f"Estimated costs: {_money(self.est_costs)}" + ("  (" + ZERO_COST_NOTE + ")" if self.zero_costs else ""))
        lines.append(self.order_note)
        if self.warnings:
            lines.append("")
            lines.append("WARNINGS")
            lines.extend(f"  - {w}" for w in self.warnings)
        if self.notes:
            lines.append("")
            lines.append("NOTES")
            lines.extend(f"  - {w}" for w in self.notes)
        if self.data_quality:
            lines.append("")
            lines.append("DATA QUALITY (symbols involved)")
            lines.extend(f"  - {w}" for w in self.data_quality)
        if self.report_dir is not None:
            lines.append("")
            lines.append(f"Saved to runs/{self.report_dir.name}/")
        return "\n".join(lines)

    def to_alert_text(self, max_lines: int = 8) -> str:
        """Short plain-text summary for Telegram / email (counts, top lines, path, regime)."""
        c = self.counts()
        lines = [f"{self.strategy_name} {_d(self.as_of)}: {c[BUY]} BUY, {c[SELL]} SELL, {c[HOLD]} HOLD"]
        if self.label:
            lines.append(f"[{self.label}]")
        lines.append(f"Regime: {self.regime or 'n/a'} | Portfolio {_money(self.portfolio_value)} | Cash {_money(self.cash)}")
        actionable = [r for r in self.rows if r.action in (SELL, BUY)]
        for r in actionable[:max_lines]:
            lines.append(f"{r.action} {r.symbol} x{_int(r.qty)} @~{r.ref_price:,.2f} ({r.reason})")
        if len(actionable) > max_lines:
            lines.append(f"... and {len(actionable) - max_lines} more")
        if not actionable:
            lines.append("No trades: hold everything.")
        lines.append("Orders: " + ("next trading day at the open." if self.fill_mode == "next_open"
                                   else "same_close (parity setting, not tradable)."))
        if self.warnings:
            lines.append(f"{len(self.warnings)} warning(s): " + "; ".join(self.warnings[:2]))
        if self.report_dir is not None:
            lines.append(f"Report: runs/{self.report_dir.name}/suggestion.html")
        lines.append(f"Next signal: {_d(self.next_signal)}")
        return "\n".join(lines)

    # ------------------------------------------------------------- html ---
    def to_html(self) -> str:
        e = html.escape
        c = self.counts()
        regime = self.regime if self.regime else "n/a (no regime filter)"
        rows_html = []
        for r in self.rows:
            rows_html.append(
                f"<tr class='{e(r.action.lower())}'><td>{e(r.action)}</td><td>{e(r.symbol)}</td>"
                f"<td>{e(r.reason)}</td><td class='n'>{e(_int(r.rank))}</td>"
                f"<td class='n'>{r.ref_price:,.2f}</td><td class='n'>{e(_int(r.qty))}</td>"
                f"<td class='n'>{e(_money(r.value))}</td><td class='n'>{e(_pct(r.pnl_pct))}</td>"
                f"<td class='n'>{e(_pct(r.sl_dist_pct))}</td><td class='n'>{e(_pct(r.trail_dist_pct))}</td>"
                f"<td>{e(r.note)}</td></tr>"
            )
        if not rows_html:
            rows_html.append("<tr><td colspan='11'>No positions and no entries.</td></tr>")
        banner = f"<p class='banner'>{e(self.label)}</p>" if self.label else ""
        warn = ""
        if self.warnings:
            warn = "<h2>Warnings</h2><ul>" + "".join(f"<li>{e(w)}</li>" for w in self.warnings) + "</ul>"
        if self.notes:
            warn += "<h2>Notes</h2><ul>" + "".join(f"<li>{e(w)}</li>" for w in self.notes) + "</ul>"
        dq = ""
        if self.data_quality:
            dq = "<h2>Data quality (symbols involved)</h2><ul>" + "".join(f"<li>{e(w)}</li>" for w in self.data_quality) + "</ul>"
        index_line = ""
        if self.index_close is not None and self.index_dma is not None:
            index_line = (f"<p>{e(str(self.index_symbol))} {self.index_close:,.2f} vs "
                          f"{e(str(self.dma_period))}-DMA {self.index_dma:,.2f}</p>")
        cost_line = e(f"Estimated costs: {_money(self.est_costs)}") + (" " + e(ZERO_COST_NOTE) if self.zero_costs else "")
        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{e(self.strategy_name)} suggestions {e(_d(self.as_of))}</title>
<style>
body{{font-family:-apple-system,"Segoe UI",system-ui,sans-serif;margin:24px auto;max-width:1100px;color:#1f2328;font-size:14px;line-height:1.5}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:24px}}
table{{border-collapse:collapse;width:100%}} th,td{{border:1px solid #e5e7eb;padding:4px 8px;text-align:left}}
th{{background:#f7f8fa}} td.n{{text-align:right;font-variant-numeric:tabular-nums}}
tr.buy td:first-child{{color:#0a7a35;font-weight:600}} tr.sell td:first-child{{color:#b42318;font-weight:600}}
.banner{{background:#fff4e5;border:1px solid #f5c26b;padding:6px 10px;font-weight:600}}
.muted{{color:#57606a}} .kpi span{{display:inline-block;margin-right:18px}}
</style></head><body>
<h1>{e(self.strategy_name)} &mdash; signal date {e(_d(self.as_of))}</h1>
{banner}
<p class="muted">Generated {e(self.generated_at.strftime('%Y-%m-%d %H:%M'))}; data up to {e(_d(self.last_data_date))};
next scheduled signal {e(_d(self.next_signal))} ({e(self.schedule_text)})</p>
<p class="kpi"><span>Regime: <b>{e(regime)}</b></span><span>Cash {e(_money(self.cash))}</span>
<span>Holdings {e(_money(self.holdings_value))}</span><span>Portfolio {e(_money(self.portfolio_value))}</span>
<span>Allocation per new slot {e(_money(self.allocation))}</span></p>
{index_line}
<p><b>{c[BUY]} BUY, {c[SELL]} SELL, {c[HOLD]} HOLD</b></p>
<table><tr><th>Action</th><th>Symbol</th><th>Reason</th><th>Rank</th><th>Ref price</th><th>Qty</th><th>Value</th>
<th>P&amp;L %</th><th>SL dist %</th><th>Trail dist %</th><th>Note</th></tr>
{''.join(rows_html)}
</table>
<p class="muted">SL dist / Trail dist = % the price can still fall before that stop fires (&le; 0: breached).</p>
<p>{cost_line}</p>
<p>{e(self.order_note)}</p>
{warn}{dq}
<p class="muted" style="border-top:1px solid #e5e7eb;margin-top:24px;padding-top:8px;text-align:center;font-size:12px">Orders are placed manually; this report is not investment advice.</p>
</body></html>
"""

    # ------------------------------------------------------------- save ---
    def save(self, out_root: Optional[Path] = None) -> Path:
        """Write the four output files to ``<runs>/suggest_<strategy>_<signal_date>_<timestamp>/``."""
        root = Path(out_root) if out_root is not None else paths.runs_dir()
        stamp = self.generated_at.strftime("%Y%m%d_%H%M%S")
        base = f"suggest_{self.strategy_name}_{self.as_of:%Y-%m-%d}_{stamp}"
        out = root / base
        n = 1
        while out.exists():
            out = root / f"{base}_{n}"
            n += 1
        out.mkdir(parents=True)
        self.report_dir = out
        self.to_frame().to_csv(out / "suggestions.csv", index=False)
        (out / "suggestion.html").write_text(self.to_html(), encoding="utf-8")
        (out / "suggestion.txt").write_text(self.to_text() + "\n", encoding="utf-8")
        (out / "meta.json").write_text(json.dumps(self.to_meta(), indent=2) + "\n", encoding="utf-8")
        return out


# ------------------------------------------------------------- formatting ---

def _d(ts) -> str:
    return "n/a" if ts is None or pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


def _f(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v)


def _money(v) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:,.0f}"


def _int(v) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else str(int(v))


def _pct(v) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:+.1f}"


# ------------------------------------------------------------------ logic ---

def _exit_param(strategy, block_name: str, key: str) -> Optional[float]:
    for spec in strategy.exits:
        if spec.name == block_name:
            return float(blocks.get_block(block_name).resolve(dict(spec.params))[key])
    return None


def _schedule_text(strategy) -> str:
    s = strategy.schedule
    if s.frequency == "monthly":
        return "monthly, first trading day"
    names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    wd = names[s.weekday] if s.weekday is not None else "Fri"
    return f"{s.frequency}, {wd}"


def _previous_business_day(today: pd.Timestamp) -> pd.Timestamp:
    return (today - pd.offsets.BDay(1)).normalize()


def _index_state(strategy, data, as_of):
    """(index close, DMA, period) for the regime display; Nones without a regime / index data."""
    if strategy.regime is None or data.index_close is None:
        return None, None, None
    ic = data.index_close.loc[data.index_close.index <= as_of].dropna()
    ic = ic[ic > 0]
    if len(ic) == 0:
        return None, None, None
    period = int(blocks.get_block(strategy.regime.block).resolve(dict(strategy.regime.params)).get("dma_period", 0)) or None
    dma = float(ic.iloc[-int(period):].mean()) if period and len(ic) >= period else None
    return float(ic.iloc[-1]), dma, period


def _symbol_data_checks(symbols, data, as_of, calendar) -> List[str]:
    out: List[str] = []
    for sym in sorted(symbols):
        if sym not in data.closes.columns:
            out.append(f"{sym}: no price data in the store")
            continue
        col = data.closes[sym].loc[data.closes.index <= as_of].dropna()
        if len(col) == 0:
            out.append(f"{sym}: no close on or before {as_of.date()}")
            continue
        last = col.index[-1]
        if last < as_of:
            behind = int(((calendar > last) & (calendar <= as_of)).sum())
            out.append(f"{sym}: last price is {last.date()} ({behind} trading day(s) before {as_of.date()}); marked at that price")
    return out


def _store_quality(store, symbols, as_of) -> List[str]:
    """Recent (<= 30 days before as_of) quality issues for the involved symbols."""
    from core.data.quality import run_quality

    try:
        rep = run_quality(store, symbols=sorted(symbols))
    except Exception as exc:  # a quality check must never block a suggestion
        return [f"data-quality check could not run ({type(exc).__name__})"]
    cutoff = as_of - pd.Timedelta(days=30)
    out = []
    for issue in rep.issues:
        if issue.kind == "gap":
            continue
        if issue.kind in ("jump", "non_positive", "duplicate_dates") and issue.dates:
            if not any(pd.Timestamp(d) >= cutoff for d in issue.dates):
                continue
        out.append(f"{issue.symbol}: {issue.kind} - {issue.detail}")
    return out


def suggest(
    strategy,
    data,
    holdings: Mapping[str, Any],
    cash: float,
    as_of=None,
    today=None,
    store=None,
) -> SuggestionReport:
    """Compute the suggestion for ``as_of`` (default: last stored trading day). See module docstring.

    ``data`` is a ``core.pricedata.PriceData`` (``load_price_data`` builds it from the store);
    ``holdings`` is the engine structure (``core.holdings.load_holdings``); ``today`` (default: the
    wall clock) is only used for the staleness check; ``store`` (a ``PriceStore``) enables the
    data-quality quick check.
    """
    today_ts = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.now().normalize()
    closes = data.closes
    if closes is None or closes.shape[1] == 0 or len(closes) == 0:
        raise SuggestError("no price data for the strategy universe (run data update first)")
    calendar = data.calendar if data.calendar is not None and len(data.calendar) else closes.index
    last_data = pd.Timestamp(calendar.max()).normalize()

    warnings: List[str] = []
    notes: List[str] = []
    if as_of is None:
        as_of_ts = last_data
        historical = False
    else:
        as_of_ts = pd.Timestamp(as_of).normalize()
        if as_of_ts > last_data:
            raise SuggestError(f"as-of {as_of_ts.date()} is after the last stored trading day {last_data.date()}; update the data first")
        if as_of_ts not in calendar:
            raise SuggestError(f"as-of {as_of_ts.date()} is not a trading day in the stored calendar")
        historical = as_of_ts < last_data

    stale = False
    if not historical:
        prev_bday = _previous_business_day(today_ts)
        if last_data < prev_bday:
            stale = True
            warnings.append(f"STALE DATA: last stored trading day is {last_data.date()}, older than the previous business day "
                            f"{prev_bday.date()} ({(today_ts - last_data).days} days behind today {today_ts.date()}). Run data update first.")

    sched = strategy.schedule
    sched_kwargs = dict(calendar=calendar, frequency=sched.frequency, weekday=sched.weekday, anchor=sched.anchor)
    scheduled = bool(is_rebalance_day(as_of_ts, **sched_kwargs))
    if not scheduled:
        warnings.append(f"OFF-SCHEDULE / PREVIEW: {as_of_ts.date()} is not a scheduled signal date for this strategy "
                        f"({_schedule_text(strategy)}); the suggestion is computed anyway but is not a rebalance.")
    next_signal = next_rebalance(today=as_of_ts + pd.Timedelta(days=1), **sched_kwargs)

    fill_mode = strategy.execution.fill
    if fill_mode == "same_close":
        warnings.append(SAME_CLOSE_WARNING)
        order_note = "Backtest parity mode (same_close): not a real order instruction."
    else:
        order_note = NEXT_OPEN_NOTE

    cash = float(cash)
    ev = engine.evaluate(strategy, as_of_ts, holdings, data, cash=cash)
    warnings.extend(ev.warnings)

    costs = strategy.costs
    fee_rate = float(costs.brokerage_pct + costs.stt_pct + costs.other_pct)
    slip = float(costs.slippage_pct)
    sl_pct = _exit_param(strategy, "hard_stop", "sl_pct")
    trail_pct = _exit_param(strategy, "trailing_stop", "trail_pct")
    n_hold = int(strategy.capital.n_hold)

    sells = [t for t in ev.trades if t.action == SELL]
    holds = [t for t in ev.trades if t.action == HOLD]
    buys = [t for t in ev.trades if t.action == BUY]
    kept_value = sum(t.qty * t.ref_price for t in holds)
    allocation = ev.allocation

    # With costs set, re-size BUYs like the backtest does at fill time (fee + slippage in the unit cost).
    buy_qty = {t.symbol: t.qty for t in buys}
    if (fee_rate > 0 or slip > 0) and buys:
        cash_left = cash + sum(t.qty * t.ref_price * (1 - slip) * (1 - fee_rate) for t in sells)
        allocation = (kept_value + cash_left) / n_hold
        buy_qty = {}
        for t in buys:
            unit = t.ref_price * (1 + slip) * (1 + fee_rate)
            q = int(math.floor(allocation / unit))
            if q < 1 or q * unit > cash_left:
                warnings.append(f"BUY {t.symbol} dropped after costs: qty {q}, needs {q * unit:,.0f} vs cash {cash_left:,.0f}")
                continue
            cash_left -= q * unit
            buy_qty[t.symbol] = q
        if buy_qty:
            notes.append("BUY quantities were re-sized with the strategy costs (fee + slippage) at the as_of close; the real fill price will differ.")
    skip_entries = ev.regime == "BEAR" and strategy.regime is not None and strategy.regime.skip_entries
    empty_slots = n_hold - len(holds) - len(buy_qty)
    if empty_slots > 0 and not skip_entries:
        notes.append(f"{empty_slots} of {n_hold} slots stay empty (no further eligible candidate fits the cash / rank limit).")

    rows: List[SuggestionRow] = []
    est_total = 0.0
    for t in ev.trades:
        if t.action == BUY and t.symbol not in buy_qty:
            continue
        qty = buy_qty[t.symbol] if t.action == BUY else t.qty
        value = qty * t.ref_price if qty is not None else None
        cost = 0.0
        if value is not None and t.action in (BUY, SELL):
            cost = value * fee_rate + value * slip
        est_total += cost
        row = SuggestionRow(
            symbol=t.symbol, action=t.action, reason=REASON_LABELS.get(t.reason, t.reason), rank=t.rank,
            ref_price=t.ref_price, qty=qty, value=value, pnl_pct=t.pnl_pct, entry_price=t.entry_price,
            peak_price=t.peak_price, est_cost=cost,
        )
        if t.entry_price is not None:
            if sl_pct is not None:
                row.sl_level = t.entry_price * (1 - sl_pct)
                row.sl_dist_pct = (t.ref_price - row.sl_level) / t.ref_price * 100.0
            if trail_pct is not None and t.peak_price is not None:
                row.trail_level = t.peak_price * (1 - trail_pct)
                row.trail_dist_pct = (t.ref_price - row.trail_level) / t.ref_price * 100.0
        if t.action == SELL and t.rank is None:
            row.note = "not scored (insufficient history or no data)"
        rows.append(row)
    rows.sort(key=lambda r: (ACTION_ORDER[r.action], r.rank if r.rank is not None else 10**9, r.symbol))

    held_value = sum(t.qty * t.ref_price for t in sells + holds)
    involved = {t.symbol for t in sells + holds} | set(buy_qty)
    quality = _symbol_data_checks(involved, data, as_of_ts, calendar)
    if store is not None:
        quality.extend(_store_quality(store, involved, as_of_ts))
    if quality:
        warnings.append(f"{len(quality)} data-quality flag(s) on the symbols involved (see the data-quality section).")

    idx_close, idx_dma, dma_period = _index_state(strategy, data, as_of_ts)
    return SuggestionReport(
        strategy_name=strategy.name, as_of=as_of_ts, generated_at=datetime.now(), rows=rows,
        regime=ev.regime, index_symbol=strategy.benchmark if idx_close is not None else None,
        index_close=idx_close, index_dma=idx_dma, dma_period=dma_period, cash=cash,
        holdings_value=held_value, portfolio_value=held_value + cash, allocation=allocation,
        fill_mode=fill_mode, order_note=order_note, scheduled=scheduled, next_signal=next_signal,
        historical=historical, stale=stale, last_data_date=last_data, warnings=warnings, notes=notes,
        data_quality=quality, fee_rate=fee_rate, slippage=slip, est_costs=est_total,
        schedule_text=_schedule_text(strategy), evaluation=ev,
    )
