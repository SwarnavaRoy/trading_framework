"""Compare several saved runs: one HTML page and one Excel file.

``compare_runs(run_dirs_or_names, out_dir)`` reads the run folders written by
``core.backtest.save_result`` (``trades.csv``, ``equity_daily.csv``, ``snapshots.csv``,
``run_meta.json``, ``strategy.yaml``) through ``core.report.load_run`` and recomputes the metrics
from those tables with ``core.metrics.compute_metrics``. The backtest is never re-run and the
run folders are never modified.

Outputs in ``out_dir`` (``comparison.html``, ``comparison.xlsx``; default
``runs/compare_<timestamp>/``): one chart with every equity curve normalised to 100 at its own
first date plus the benchmark, one drawdown chart, and a side-by-side metrics table (CAGR, MaxDD,
Sharpe, Sortino, Calmar, volatility, trades, win rate, profit factor, costs, turnover, alpha).
Runs on different date ranges are plotted on their own dates; the table lists each run's period so
differences in length are visible. The benchmark line is taken from the run with the longest
period. Like ``report.html`` the page is fully self-contained (inline plotly.js, no CDN).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from core import paths
from core.metrics import Metrics, compute_metrics
from core.report import (
    BM_COLOR,
    CSS,
    DARK,
    SERIES_COLORS,
    SavedRun,
    _Figures,
    _floats,
    _iso,
    _title,
    costs_are_zero,
    esc,
    fdate,
    fnum,
    load_run,
)

COMPARE_HTML = "comparison.html"
COMPARE_XLSX = "comparison.xlsx"

# (label, Metrics attribute, format spec, suffix, is_percent_point)
METRIC_ROWS = [
    ("Period", None, "", "", False),
    ("Fill model", None, "", "", False),
    ("Final value", "final_value", ",.0f", "", False),
    ("CAGR %", "cagr_pct", ".2f", "", False),
    ("Max drawdown %", "max_dd_pct", ".2f", "", False),
    ("Sharpe", "sharpe", ".2f", "", False),
    ("Sortino", "sortino", ".2f", "", False),
    ("Calmar", "calmar", ".2f", "", False),
    ("Volatility %", "volatility_pct", ".2f", "", False),
    ("Benchmark CAGR %", "bm_cagr_pct", ".2f", "", False),
    ("Alpha %", "alpha_pct", "+.2f", "", False),
    ("Trades", "n_trades", ".0f", "", False),
    ("Trade win rate %", "trade_win_rate_pct", ".1f", "", False),
    ("Profit factor", "profit_factor", ".2f", "", False),
    ("Avg hold days", "avg_hold_days", ".0f", "", False),
    ("Costs paid", "total_costs", ",.0f", "", False),
    ("Turnover % / year", "turnover_pct", ".0f", "", False),
    ("Monthly win rate %", "win_rate_m_pct", ".1f", "", False),
    ("Costs modelled", None, "", "", False),
]


@dataclass
class ComparedRun:
    label: str
    run: SavedRun
    metrics: Metrics


def _unique_labels(runs: List[SavedRun]) -> List[str]:
    """Strategy names; when a name repeats, the run folder name is appended to tell them apart.

    If that is still not unique (the same folder given twice) a ``#n`` suffix is added.
    """
    names = [r.result.strategy_name for r in runs]
    out = [f"{n} ({r.run_dir.name})" if names.count(n) > 1 else n for r, n in zip(runs, names)]
    seen: Dict[str, int] = {}
    final = []
    for label in out:
        seen[label] = seen.get(label, 0) + 1
        final.append(label if out.count(label) == 1 else f"{label} #{seen[label]}")
    return final


def metric_value(m: Metrics, run: SavedRun, key: str, attr: Optional[str], spec: str) -> Any:
    """Raw value shown in the table for one row (strings for the textual rows)."""
    if key == "Period":
        return f"{fdate(m.start_date)} to {fdate(m.end_date)}"
    if key == "Fill model":
        return run.result.fill_mode
    if key == "Costs modelled":
        if run.strategy is None:
            return "unknown"
        return "no (zero costs)" if costs_are_zero(run.strategy) else "yes"
    return getattr(m, attr)


def metrics_table(compared: List[ComparedRun]) -> pd.DataFrame:
    """Metrics side by side: index = metric label, columns = run labels (raw values)."""
    data: Dict[str, List[Any]] = {}
    for label, attr, spec, _suffix, _pp in METRIC_ROWS:
        data[label] = [metric_value(c.metrics, c.run, label, attr, spec) for c in compared]
    return pd.DataFrame(data, index=[c.label for c in compared]).T


def _fmt(value: Any, spec: str) -> str:
    if isinstance(value, str):
        return value
    return fnum(value, spec) or "n/a"


def _best_index(values: List[Any], higher_is_better: bool) -> Optional[int]:
    nums = [(i, float(v)) for i, v in enumerate(values) if v is not None and not isinstance(v, str)
            and not pd.isna(v)]
    if len(nums) < 2:
        return None
    pick = max if higher_is_better else min
    return pick(nums, key=lambda t: t[1])[0]


HIGHER_IS_BETTER = {
    "CAGR %": True, "Max drawdown %": True, "Sharpe": True, "Sortino": True, "Calmar": True,
    "Alpha %": True, "Profit factor": True, "Trade win rate %": True, "Final value": True,
    "Volatility %": False, "Costs paid": False, "Turnover % / year": False,
}


def _table_html(compared: List[ComparedRun]) -> str:
    head = "<tr><th>Metric</th>" + "".join(f"<th>{esc(c.label)}</th>" for c in compared) + "</tr>"
    rows = []
    for label, attr, spec, _s, _pp in METRIC_ROWS:
        vals = [metric_value(c.metrics, c.run, label, attr, spec) for c in compared]
        best = _best_index(vals, HIGHER_IS_BETTER[label]) if label in HIGHER_IS_BETTER else None
        cells = []
        for i, v in enumerate(vals):
            style = " style=\"color:#F5A623; font-weight:700;\"" if best is not None and i == best else ""
            cells.append(f"<td{style}>{esc(_fmt(v, spec))}</td>")
        rows.append(f"<tr><td><strong>{esc(label)}</strong></td>{''.join(cells)}</tr>")
    return f"<div class=\"table-container\"><table class=\"rules-table\"><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table></div>"


def _equity_fig(compared: List[ComparedRun]):
    import plotly.graph_objects as go

    fig = go.Figure()
    for i, c in enumerate(compared):
        eq = c.run.result.equity_daily
        if not len(eq):
            continue
        base = pd.to_numeric(eq["portfolio_value"], errors="coerce")
        base = base.iloc[0] if len(base) else float("nan")
        norm = pd.to_numeric(eq["portfolio_value"], errors="coerce") / base * 100.0
        fig.add_trace(go.Scatter(x=_iso(eq["date"]), y=_floats(norm), mode="lines", name=c.label,
                                 line=dict(color=SERIES_COLORS[i % len(SERIES_COLORS)], width=2.3)))
    longest = max(compared, key=lambda c: len(c.run.result.equity_daily), default=None)
    if longest is not None and len(longest.run.result.equity_daily):
        eq = longest.run.result.equity_daily
        bm = pd.to_numeric(eq["bm_close"], errors="coerce") if "bm_close" in eq else pd.Series(dtype=float)
        if bm.notna().any():
            first = bm.dropna().iloc[0]
            fig.add_trace(go.Scatter(x=_iso(eq["date"]), y=_floats(bm / first * 100.0), mode="lines",
                                     name=f"Benchmark ({_benchmark_name(longest)})",
                                     line=dict(color=BM_COLOR, width=1.8, dash="dash")))
    fig.update_layout(
        **DARK, title=_title("Equity curves (each normalised to 100 at its first date)"),
        xaxis=dict(gridcolor="#2D3748", title="Date"), yaxis=dict(gridcolor="#2D3748", title="Normalised equity"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _benchmark_name(c: ComparedRun) -> str:
    return c.run.strategy.benchmark if c.run.strategy is not None else "index"


def _drawdown_fig(compared: List[ComparedRun]):
    import plotly.graph_objects as go

    fig = go.Figure()
    worst = 0.0
    for i, c in enumerate(compared):
        dd = c.metrics.drawdown
        if dd.empty:
            continue
        worst = min(worst, float(dd.min()))
        fig.add_trace(go.Scatter(x=_iso(dd.index), y=_floats(dd), mode="lines", name=c.label,
                                 line=dict(color=SERIES_COLORS[i % len(SERIES_COLORS)], width=1.6)))
    fig.update_layout(**DARK, title=_title("Daily drawdown (%)"), xaxis=dict(gridcolor="#2D3748", title="Date"),
                      yaxis=dict(gridcolor="#2D3748", title="Drawdown %", range=[min(worst * 1.15, -5), 2]),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def build_comparison_html(compared: List[ComparedRun], out_name: str = "") -> str:
    figs = _Figures()
    equity_div = figs.div(_equity_fig(compared))
    dd_div = figs.div(_drawdown_fig(compared))
    table = _table_html(compared)
    notes = []
    for c in compared:
        if c.run.strategy is not None and costs_are_zero(c.run.strategy):
            notes.append(f"{c.label}: costs are zero - results are optimistic.")
        for w in c.metrics.warnings:
            notes.append(f"{c.label}: {w}")
    fills = {c.run.result.fill_mode for c in compared}
    if len(fills) > 1:
        notes.append("The runs use different fill models (" + ", ".join(sorted(fills)) + "): same_close results "
                     "are optimistic compared with next_open.")
    starts = {fdate(c.metrics.start_date) for c in compared}
    ends = {fdate(c.metrics.end_date) for c in compared}
    if len(starts) > 1 or len(ends) > 1:
        notes.append("The runs cover different periods, so CAGR, drawdown and Sharpe are not strictly comparable.")
    notes.append("Survivorship bias: results use today's list of constituents and flatter every strategy.")
    notes_html = "<ul>" + "".join(f"<li>{esc(n)}</li>" for n in notes) + "</ul>"
    sources = "".join(f"<li>{esc(c.label)}: {esc(c.run.run_dir.name)}</li>" for c in compared)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Strategy comparison</title>
    <style>{CSS}</style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Strategy comparison</h1>
            <p>{len(compared)} runs &nbsp;|&nbsp; {esc(out_name)}</p>
        </div>
        <div class="section-card" id="equity">{equity_div}</div>
        <div class="section-card" id="drawdown">{dd_div}</div>
        <div class="section-card" id="metrics"><h2 class="section-title">Metrics side by side</h2>{table}
            <p class="muted">The best value in each row is highlighted where a higher (or lower, for volatility, costs and turnover) number is better.</p></div>
        <div class="section-card" id="notes"><h2 class="section-title">Notes</h2><div class="notes-box"><strong>Notes</strong>{notes_html}</div>
            <h3 style="color:#A0AEC0; font-size:14px; margin-top:20px;">Source run folders</h3><ul class="muted">{sources}</ul></div>
    </div>
</body>
</html>
"""


@dataclass
class ComparisonOutput:
    html_path: Path
    xlsx_path: Path
    table: pd.DataFrame
    labels: List[str]


def compare_runs(run_dirs_or_names: Sequence[Union[str, Path]], out_dir: Union[str, Path, None] = None) -> ComparisonOutput:
    """Build ``comparison.html`` and ``comparison.xlsx`` from two or more saved run folders.

    ``run_dirs_or_names`` are run folder paths or folder names under ``runs/``. ``out_dir`` is
    created (default ``runs/compare_<timestamp>/``); the compared folders are only read.
    """
    items = list(run_dirs_or_names)
    if len(items) < 1:
        raise ValueError("compare needs at least one run folder")
    runs = [load_run(x) for x in items]
    labels = _unique_labels(runs)
    compared = []
    for label, run in zip(labels, runs):
        res = run.result
        compared.append(ComparedRun(label, run, compute_metrics(
            res.equity_daily, res.trades, res.snapshots, initial_capital=res.initial_capital,
            open_positions=res.open_positions)))

    if out_dir is None:
        out_dir = paths.runs_dir() / f"compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    html = build_comparison_html(compared, out.name)
    html_path = out / COMPARE_HTML
    html_path.write_text(html, encoding="utf-8")

    table = metrics_table(compared)
    xlsx_path = out / COMPARE_XLSX
    _write_xlsx(xlsx_path, compared, table)
    return ComparisonOutput(html_path, xlsx_path, table, labels)


def _write_xlsx(path: Path, compared: List[ComparedRun], table: pd.DataFrame) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Font

    shown = table.copy()
    shown.insert(0, "Metric", shown.index)
    shown = shown.reset_index(drop=True)
    curves = None
    for c in compared:
        eq = c.run.result.equity_daily
        if not len(eq):
            continue
        base = pd.to_numeric(eq["portfolio_value"], errors="coerce").iloc[0]
        s = pd.Series((pd.to_numeric(eq["portfolio_value"], errors="coerce") / base * 100.0).to_numpy(),
                      index=pd.to_datetime(eq["date"]), name=c.label)
        curves = s.to_frame() if curves is None else curves.join(s, how="outer")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        shown.to_excel(writer, sheet_name="Metrics", index=False)
        if curves is not None:
            out = curves.sort_index().reset_index()
            out.columns = ["date"] + list(curves.columns)
            out["date"] = out["date"].map(fdate)
            out.to_excel(writer, sheet_name="Equity_Normalised", index=False)
        else:
            pd.DataFrame(columns=["date"]).to_excel(writer, sheet_name="Equity_Normalised", index=False)
    wb = load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.font = Font(bold=True)
        ws.column_dimensions["A"].width = 24
        for cell in (c for row in ws.iter_rows() for c in row):
            if cell.data_type == "f":
                cell.data_type = "s"
    wb.save(path)
