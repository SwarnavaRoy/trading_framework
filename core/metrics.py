"""Performance metrics from the tables of a ``BacktestResult`` (or the CSVs of a saved run).

Everything here is a pure function over pandas tables: no I/O, no plotting. The formulas
replicate ``N500_Momentum_V1.py`` lines 581-657 (the V1 CODE, which wins over the prompt text
where they differ). Conventions found in the V1 code:

* **CAGR** is measured from ``INITIAL_CAPITAL`` to the final daily portfolio value, over
  ``years = (last_daily_date - first_daily_date).days / 365.25`` (``years <= 0`` becomes 1.0).
  It is NOT measured from the first daily value. Runs shorter than a year are annualised the
  same way (the number is an extrapolation; ``Metrics.short_history`` flags it).
* **Max drawdown** is the minimum of the DAILY drawdown series
  ``(value - running_peak) / running_peak`` where the running peak starts at the first daily
  value (initial capital is not part of the peak). ``max_dd_monthly_pct`` is the same on the
  rebalance-snapshot values (V1 printed both; the KPI card uses the daily one).
* **Sharpe, Sortino, volatility** use MONTHLY returns, not daily: ``Rf = 6%`` p.a.
  (``0.06 / 12`` per month), sample standard deviation (``ddof=1``), annualised with
  ``sqrt(12)``. ``Sharpe = (mean - Rf/12) / std * sqrt(12)``.
  ``Sortino = (mean * 12 - Rf) / (std_of_negative_months * sqrt(12))`` where the "downside
  deviation" is simply the sample std of the negative months only (V1 requires more than one
  negative month, otherwise Sortino is 0). ``volatility_pct = std * sqrt(12) * 100``.
  The monthly series is the first monthly return = ``value_1 / INITIAL_CAPITAL - 1`` and then
  ``pct_change`` of the portfolio value. For a MONTHLY schedule V1 uses one value per rebalance;
  here (so weekly and bi-weekly runs work too) the value of a calendar month is the LAST
  rebalance snapshot of that month, which is identical to V1 for monthly schedules.
* **Deviation from V1 (edge cases only):** V1 replaces a zero or NaN standard deviation by
  ``0.0001``, which turns a flat equity curve into a Sharpe of about -170. Here Sharpe,
  Sortino and volatility are 0.0 when there are fewer than two months or no variance.
* **Calmar** = ``CAGR% / abs(max daily drawdown%)``, 0.0 when there is no drawdown.
* **Monthly win rate** = share of months with a return above zero.
* **Alpha** = ``CAGR% - benchmark CAGR%`` (a simple difference of CAGRs, not a regression
  alpha). The benchmark CAGR uses the same ``years`` and the first and last ``bm_close`` of the
  daily table.
* **Trade statistics**: win = ``pnl_inr > 0``; ``avg_hold_days`` is the mean of the calendar
  ``hold_days``; ``avg_pnl_pct``, best and worst use ``pnl_pct``; exit counts by
  ``exit_reason``. V1 has no profit factor, average win/loss, costs or turnover: they are new.
* **Annual returns** (V1 lines 640-647): per calendar year of the daily series, end value over
  the previous year-end value, the first year against ``INITIAL_CAPITAL``.

New in this framework (not in V1)
---------------------------------
* ``total_costs`` is the sum of ``costs_paid`` over CLOSED trades (entry and exit fees plus
  slippage). Costs of positions still open at the end are not in the trade table, so they are
  not included.
* ``turnover_pct`` = traded value / average daily equity / years * 100, where traded value is
  ``qty * entry_price`` plus ``qty * exit_price`` of closed trades plus ``qty * entry_price`` of
  the open positions (one side only for those). 100 means the portfolio turns over once a year.
* ``profit_factor`` = gross profit / gross loss in INR (``None`` when there is no loss).

Input tables use the column names of ``core.backtest`` (``TRADE_COLUMNS``, ``SNAPSHOT_COLUMNS``,
``EQUITY_COLUMNS``, ``OPEN_COLUMNS``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

RF_ANNUAL = 0.06
DAYS_PER_YEAR = 365.25
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass
class Metrics:
    """All metrics of one run. ``to_dict()`` gives the scalars; tables are DataFrames/Series."""

    # period and capital
    initial_capital: float = 0.0
    final_value: float = 0.0
    start_date: Optional[pd.Timestamp] = None
    end_date: Optional[pd.Timestamp] = None
    years: float = 0.0
    short_history: bool = False
    total_return_pct: float = 0.0
    # return and risk
    cagr_pct: float = 0.0
    max_dd_pct: float = 0.0
    max_dd_peak_date: Optional[pd.Timestamp] = None
    max_dd_trough_date: Optional[pd.Timestamp] = None
    max_dd_recovery_date: Optional[pd.Timestamp] = None
    max_dd_monthly_pct: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    volatility_pct: float = 0.0
    win_rate_m_pct: float = 0.0
    n_months: int = 0
    n_rebalances: int = 0
    avg_n_held: float = 0.0
    # benchmark
    bm_cagr_pct: Optional[float] = None
    bm_max_dd_pct: Optional[float] = None
    alpha_pct: Optional[float] = None
    # trades
    n_trades: int = 0
    trade_win_rate_pct: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    avg_win_inr: float = 0.0
    avg_loss_inr: float = 0.0
    profit_factor: Optional[float] = None
    avg_hold_days: float = 0.0
    avg_pnl_pct: float = 0.0
    best_trade_pct: float = 0.0
    worst_trade_pct: float = 0.0
    exit_reasons: Dict[str, int] = field(default_factory=dict)
    exit_sl: int = 0
    exit_trail: int = 0
    exit_regime: int = 0
    exit_rotation: int = 0
    # costs and turnover (new)
    total_costs: float = 0.0
    traded_value: float = 0.0
    turnover_pct: float = 0.0
    # regime
    regime_enabled: bool = False
    bear_rebalances: Optional[int] = None
    bear_months: Optional[int] = None
    # tables
    annual_returns: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["year", "return_pct"]))
    monthly_returns: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=list(range(1, 13))))
    monthly_series: pd.DataFrame = field(default_factory=pd.DataFrame)
    drawdown: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    warnings: List[str] = field(default_factory=list)

    _TABLES = ("annual_returns", "monthly_returns", "monthly_series", "drawdown")

    def to_dict(self) -> Dict[str, Any]:
        """Scalar metrics only (dates as ``YYYY-MM-DD`` strings), JSON friendly."""
        out: Dict[str, Any] = {}
        for f in fields(self):
            if f.name in self._TABLES:
                continue
            v = getattr(self, f.name)
            if isinstance(v, pd.Timestamp):
                v = str(v.date())
            elif isinstance(v, list):
                v = list(v)
            elif isinstance(v, dict):
                v = dict(v)
            out[f.name] = v
        return out


# ---------------------------------------------------------------- series ---

def drawdown_series(equity_daily: pd.DataFrame) -> pd.Series:
    """Daily drawdown in percent (<= 0), indexed by date, from ``portfolio_value`` (V1 ``dd_pct``)."""
    if equity_daily is None or len(equity_daily) == 0:
        return pd.Series(dtype=float)
    v = pd.to_numeric(equity_daily["portfolio_value"], errors="coerce").astype(float)
    peak = v.cummax()
    dd = (v - peak) / peak * 100.0
    dd = dd.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    dd.index = pd.to_datetime(equity_daily["date"]).to_numpy()
    return dd


def max_drawdown(equity_daily: pd.DataFrame) -> Tuple[float, Optional[pd.Timestamp], Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """``(max_dd_pct, peak_date, trough_date, recovery_date)``; dates are ``None`` without a drawdown."""
    dd = drawdown_series(equity_daily)
    if dd.empty or float(dd.min()) >= 0.0:
        return 0.0, None, None, None
    v = pd.to_numeric(equity_daily["portfolio_value"], errors="coerce").to_numpy(dtype=float)
    dates = pd.to_datetime(equity_daily["date"]).to_numpy()
    trough = int(np.argmin(dd.to_numpy()))
    peak_i = int(np.argmax(v[: trough + 1]))
    peak_value = v[peak_i]
    rec = None
    after = np.nonzero(v[trough + 1:] >= peak_value)[0]
    if len(after):
        rec = pd.Timestamp(dates[trough + 1 + int(after[0])])
    return float(dd.iloc[trough]), pd.Timestamp(dates[peak_i]), pd.Timestamp(dates[trough]), rec


def rebalance_series(snapshots: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    """One row per rebalance snapshot, like V1 ``monthly_df`` (the ``Monthly_Portfolio`` sheet).

    Columns: ``date`` (signal date), ``month_label``, ``portfolio_value``, ``cash``, ``n_held``,
    ``return_pct`` (first row against initial capital, then ``pct_change``), ``cumulative_pct``,
    ``drawdown_pct`` (against the running peak of the snapshot values), ``regime``, ``holdings``,
    ``exits``, ``entries``.
    """
    cols = ["date", "month_label", "portfolio_value", "cash", "n_held", "return_pct",
            "cumulative_pct", "drawdown_pct", "regime", "holdings", "exits", "entries"]
    if snapshots is None or len(snapshots) == 0:
        return pd.DataFrame(columns=cols)
    s = snapshots.copy()
    s["signal_date"] = pd.to_datetime(s["signal_date"])
    s["portfolio_value"] = pd.to_numeric(s["portfolio_value"], errors="coerce")
    s = s.dropna(subset=["portfolio_value"]).sort_values("signal_date").reset_index(drop=True)
    if s.empty:
        return pd.DataFrame(columns=cols)
    pv = s["portfolio_value"].astype(float)
    ret = pv.pct_change()
    if initial_capital and initial_capital > 0:
        ret.iloc[0] = pv.iloc[0] / initial_capital - 1.0
        cum = (pv / initial_capital - 1.0) * 100.0
    else:
        ret.iloc[0] = 0.0
        cum = pv * np.nan
    peak = pv.cummax()
    out = pd.DataFrame({
        "date": s["signal_date"],
        "month_label": s["signal_date"].dt.strftime("%b %Y"),
        "portfolio_value": pv,
        "cash": pd.to_numeric(s["cash"], errors="coerce"),
        "n_held": s["n_held"],
        "return_pct": ret * 100.0,
        "cumulative_pct": cum,
        "drawdown_pct": (pv - peak) / peak * 100.0,
        "regime": s["regime"] if "regime" in s else None,
        "holdings": s["holdings"].fillna("") if "holdings" in s else "",
        "exits": s["exits"].fillna("") if "exits" in s else "",
        "entries": s["entries"].fillna("") if "entries" in s else "",
    })
    return out[cols]


def monthly_series(snapshots: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    """One row per calendar month: the value of the LAST snapshot of the month.

    Columns: ``year``, ``month``, ``date``, ``portfolio_value``, ``return_pct`` (first month
    against initial capital, then ``pct_change``), ``cumulative_pct``, ``drawdown_pct``, ``regime``.
    For a monthly schedule this equals ``rebalance_series``.
    """
    cols = ["year", "month", "date", "portfolio_value", "return_pct", "cumulative_pct",
            "drawdown_pct", "regime"]
    rb = rebalance_series(snapshots, initial_capital)
    if rb.empty:
        return pd.DataFrame(columns=cols)
    per = rb["date"].dt.to_period("M")
    last = rb.groupby(per, sort=True).tail(1).reset_index(drop=True)
    pv = last["portfolio_value"].astype(float)
    ret = pv.pct_change()
    if initial_capital and initial_capital > 0:
        ret.iloc[0] = pv.iloc[0] / initial_capital - 1.0
        cum = (pv / initial_capital - 1.0) * 100.0
    else:
        ret.iloc[0] = 0.0
        cum = pv * np.nan
    peak = pv.cummax()
    out = pd.DataFrame({
        "year": last["date"].dt.year,
        "month": last["date"].dt.month,
        "date": last["date"],
        "portfolio_value": pv,
        "return_pct": ret * 100.0,
        "cumulative_pct": cum,
        "drawdown_pct": (pv - peak) / peak * 100.0,
        "regime": last["regime"],
    })
    return out[cols]


def monthly_returns_table(monthly: pd.DataFrame) -> pd.DataFrame:
    """Year x month (1..12) table of monthly returns in percent, NaN where there is no month."""
    if monthly is None or monthly.empty:
        return pd.DataFrame(columns=list(range(1, 13)))
    tbl = monthly.pivot_table(index="year", columns="month", values="return_pct", aggfunc="last")
    tbl = tbl.reindex(columns=list(range(1, 13)))
    tbl.index = tbl.index.astype(int)
    return tbl.sort_index()


def annual_returns_table(equity_daily: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    """V1 annual returns: year-end value over the previous year-end, first year vs initial capital."""
    if equity_daily is None or len(equity_daily) == 0:
        return pd.DataFrame(columns=["year", "return_pct"])
    d = pd.to_datetime(equity_daily["date"])
    v = pd.to_numeric(equity_daily["portfolio_value"], errors="coerce")
    rows = []
    prev = float(initial_capital)
    for year, grp in v.groupby(d.dt.year):
        end_v = float(grp.iloc[-1])
        rows.append({"year": int(year), "return_pct": ((end_v / prev) - 1.0) * 100.0 if prev > 0 else float("nan")})
        prev = end_v
    return pd.DataFrame(rows, columns=["year", "return_pct"])


def bear_periods(snapshots: pd.DataFrame, end: Optional[pd.Timestamp] = None) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Date ranges covered by BEAR rebalances: from a BEAR signal date to the next signal date.

    Consecutive BEAR rebalances are merged. The last snapshot extends to ``end`` when given.
    """
    if snapshots is None or len(snapshots) == 0 or "regime" not in snapshots:
        return []
    s = snapshots[["signal_date", "regime"]].copy()
    s["signal_date"] = pd.to_datetime(s["signal_date"])
    s = s.sort_values("signal_date").reset_index(drop=True)
    periods: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    for i, row in s.iterrows():
        if row["regime"] != "BEAR":
            continue
        start = row["signal_date"]
        stop = s["signal_date"].iloc[i + 1] if i + 1 < len(s) else (pd.Timestamp(end) if end is not None else start)
        if stop < start:
            stop = start
        if periods and periods[-1][1] >= start:
            periods[-1] = (periods[-1][0], max(periods[-1][1], stop))
        else:
            periods.append((start, stop))
    return periods


# --------------------------------------------------------------- compute ---

def _risk_ratios(monthly_ret: pd.Series) -> Tuple[float, float, float]:
    """``(sharpe, sortino, volatility_pct)`` from monthly returns (fractions), V1 formulas."""
    m = pd.to_numeric(monthly_ret, errors="coerce").dropna()
    if len(m) < 2:
        return 0.0, 0.0, 0.0
    avg = float(m.mean())
    std = float(m.std(ddof=1))
    if not math.isfinite(std) or std <= 0.0:
        return 0.0, 0.0, 0.0
    sharpe = (avg - RF_ANNUAL / 12.0) / std * math.sqrt(12)
    vol = std * math.sqrt(12) * 100.0
    sortino = 0.0
    neg = m[m < 0]
    if len(neg) > 1:
        dstd = float(neg.std(ddof=1))
        if math.isfinite(dstd) and dstd > 0.0:
            sortino = (avg * 12.0 - RF_ANNUAL) / (dstd * math.sqrt(12))
    return sharpe, sortino, vol


def _years(start: pd.Timestamp, end: pd.Timestamp) -> float:
    years = (end - start).days / DAYS_PER_YEAR
    return years if years > 0 else 1.0


def compute_metrics(
    equity_daily: pd.DataFrame,
    trades: Optional[pd.DataFrame] = None,
    snapshots: Optional[pd.DataFrame] = None,
    initial_capital: float = 1_000_000.0,
    open_positions: Optional[pd.DataFrame] = None,
) -> Metrics:
    """Compute every metric from the run tables. Never raises on empty or degenerate input.

    ``equity_daily`` needs ``date``, ``portfolio_value`` and optionally ``bm_close``;
    ``trades`` the ``core.backtest.TRADE_COLUMNS`` (``pnl_inr``, ``pnl_pct``, ``hold_days``,
    ``exit_reason``, ``qty``, ``entry_price``, ``exit_price``, ``category``, ``costs_paid``);
    ``snapshots`` the ``SNAPSHOT_COLUMNS`` (``signal_date``, ``portfolio_value``, ``n_held``,
    ``regime``); ``open_positions`` ``qty`` and ``entry_price`` (turnover only).
    Use ``metrics_for_result(result)`` for a ``BacktestResult``.
    """
    trades = trades if trades is not None else pd.DataFrame()
    snapshots = snapshots if snapshots is not None else pd.DataFrame()
    initial = float(initial_capital)
    m = Metrics(initial_capital=initial, final_value=initial)

    eq = equity_daily if equity_daily is not None else pd.DataFrame()
    if len(eq):
        eq = eq.copy()
        eq["date"] = pd.to_datetime(eq["date"])
        eq["portfolio_value"] = pd.to_numeric(eq["portfolio_value"], errors="coerce")
        eq = eq.dropna(subset=["portfolio_value"]).sort_values("date").reset_index(drop=True)
    have_equity = len(eq) > 0
    if not have_equity:
        m.warnings.append("no daily equity data: return and risk metrics are zero")

    # ---- return and drawdown
    if have_equity:
        m.start_date = eq["date"].iloc[0]
        m.end_date = eq["date"].iloc[-1]
        m.final_value = float(eq["portfolio_value"].iloc[-1])
        m.years = _years(m.start_date, m.end_date)
        m.short_history = (m.end_date - m.start_date).days < 365
        if m.short_history:
            m.warnings.append(
                f"the run covers only {(m.end_date - m.start_date).days} days: CAGR and the "
                "annualised ratios are extrapolated from less than one year")
        if initial > 0 and m.final_value > 0:
            m.cagr_pct = ((m.final_value / initial) ** (1.0 / m.years) - 1.0) * 100.0
        elif initial > 0:
            m.cagr_pct = -100.0
        m.total_return_pct = (m.final_value / initial - 1.0) * 100.0 if initial > 0 else 0.0
        m.drawdown = drawdown_series(eq)
        m.max_dd_pct, m.max_dd_peak_date, m.max_dd_trough_date, m.max_dd_recovery_date = max_drawdown(eq)
        m.calmar = m.cagr_pct / abs(m.max_dd_pct) if abs(m.max_dd_pct) > 0 else 0.0
        m.annual_returns = annual_returns_table(eq, initial)

        if "bm_close" in eq:
            bm = pd.to_numeric(eq["bm_close"], errors="coerce").dropna()
            bm = bm[bm > 0]
            if len(bm) > 1:
                m.bm_cagr_pct = ((float(bm.iloc[-1]) / float(bm.iloc[0])) ** (1.0 / m.years) - 1.0) * 100.0
                bm_dd = (bm - bm.cummax()) / bm.cummax() * 100.0
                m.bm_max_dd_pct = float(bm_dd.min())
                m.alpha_pct = m.cagr_pct - m.bm_cagr_pct

    # ---- monthly statistics from the snapshots
    rb = rebalance_series(snapshots, initial)
    m.n_rebalances = int(len(rb))
    m.avg_n_held = float(pd.to_numeric(rb["n_held"], errors="coerce").mean()) if len(rb) else 0.0
    ms = monthly_series(snapshots, initial)
    m.monthly_series = ms
    m.n_months = int(len(ms))
    m.monthly_returns = monthly_returns_table(ms)
    if len(rb):
        m.max_dd_monthly_pct = float(rb["drawdown_pct"].min())
    if len(ms):
        ret = ms["return_pct"].astype(float) / 100.0
        m.sharpe, m.sortino, m.volatility_pct = _risk_ratios(ret)
        m.win_rate_m_pct = float((ms["return_pct"] > 0).mean() * 100.0)
        if len(ms) < 2:
            m.warnings.append("fewer than two monthly observations: Sharpe, Sortino and volatility are 0")
    elif have_equity:
        m.warnings.append("no rebalance snapshots: Sharpe, Sortino and volatility are 0")

    # ---- regime
    if len(rb) and rb["regime"].notna().any():
        m.regime_enabled = True
        bear = rb["regime"] == "BEAR"
        m.bear_rebalances = int(bear.sum())
        m.bear_months = int(rb.loc[bear, "date"].dt.to_period("M").nunique())

    # ---- trades
    n = len(trades)
    m.n_trades = int(n)
    if n:
        pnl = pd.to_numeric(trades["pnl_inr"], errors="coerce")
        pct = pd.to_numeric(trades["pnl_pct"], errors="coerce")
        win = pnl > 0
        m.trade_win_rate_pct = float(win.mean() * 100.0)
        m.avg_hold_days = float(pd.to_numeric(trades["hold_days"], errors="coerce").mean())
        m.avg_pnl_pct = float(pct.mean())
        m.best_trade_pct = float(pct.max())
        m.worst_trade_pct = float(pct.min())
        if win.any():
            m.avg_win_pct = float(pct[win].mean())
            m.avg_win_inr = float(pnl[win].mean())
        if (~win).any():
            m.avg_loss_pct = float(pct[~win].mean())
            m.avg_loss_inr = float(pnl[~win].mean())
        gross_win = float(pnl[pnl > 0].sum())
        gross_loss = float(-pnl[pnl < 0].sum())
        m.profit_factor = gross_win / gross_loss if gross_loss > 0 else None
        reasons = trades["exit_reason"].fillna("").astype(str).value_counts()
        m.exit_reasons = {str(k): int(v) for k, v in reasons.items()}
        m.exit_sl = m.exit_reasons.get("SL", 0)
        m.exit_trail = m.exit_reasons.get("Trail", 0)
        m.exit_regime = m.exit_reasons.get("Regime", 0)
        m.exit_rotation = m.exit_reasons.get("Rotation", 0)
        if "costs_paid" in trades:
            m.total_costs = float(pd.to_numeric(trades["costs_paid"], errors="coerce").fillna(0.0).sum())
        q = pd.to_numeric(trades["qty"], errors="coerce")
        m.traded_value = float((q * pd.to_numeric(trades["entry_price"], errors="coerce")).sum()
                               + (q * pd.to_numeric(trades["exit_price"], errors="coerce")).sum())
    if open_positions is not None and len(open_positions):
        oq = pd.to_numeric(open_positions["qty"], errors="coerce")
        m.traded_value += float((oq * pd.to_numeric(open_positions["entry_price"], errors="coerce")).sum())
    if have_equity and m.traded_value > 0:
        avg_equity = float(eq["portfolio_value"].mean())
        if avg_equity > 0:
            m.turnover_pct = m.traded_value / avg_equity / m.years * 100.0
    return m


def metrics_for_result(result) -> Metrics:
    """``compute_metrics`` on a ``BacktestResult`` (or anything with the same attributes)."""
    return compute_metrics(
        result.equity_daily, result.trades, result.snapshots,
        initial_capital=result.initial_capital, open_positions=result.open_positions,
    )


def category_win_rates(trades: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Win rate (percent) and trade count by category, top ``top`` by trade count (V1 section 7D)."""
    if trades is None or len(trades) == 0:
        return pd.DataFrame(columns=["category", "win_rate", "n"])
    tmp = trades.assign(win=(pd.to_numeric(trades["pnl_inr"], errors="coerce") > 0).astype(float))
    tmp["category"] = tmp["category"].fillna("Unknown")
    cat = tmp.groupby("category").agg(win_rate=("win", "mean"), n=("win", "size")).reset_index()
    cat = cat.sort_values(["n", "category"], ascending=[False, True]).head(top)
    cat["win_rate"] = cat["win_rate"] * 100.0
    return cat.reset_index(drop=True)
