"""HTML and Excel reports for one backtest run, plus the loader for saved run folders.

``build_report(result, strategy, out_dir, ...)`` writes ``report.html`` and ``results.xlsx`` into
``out_dir`` (normally ``runs/<strategy>_<timestamp>/``). ``load_run(run_dir)`` rebuilds the
``BacktestResult`` and the ``Strategy`` from the files that ``core.backtest.save_result``
wrote, so a report (or a comparison) can be produced later without re-running anything.

How the HTML stays self-contained (no internet needed to view it)
-----------------------------------------------------------------
Same approach as ``N500_Momentum_V1.py`` (lines 762-767): the FIRST Plotly figure is rendered
with ``include_plotlyjs=True``, which inlines the whole plotly.js bundle (about 4.5-5 MB, the
size of the installed ``plotly`` package's JS), and every later figure with
``include_plotlyjs=False``. There is no ``<script src>``, no ``<link>``, no CDN and no web
font: the CSS is inline and the font stack is the system font. The report therefore opens
offline and weighs about 5 MB. All dynamic text (symbols, industries, strategy text, warnings)
is escaped with ``html.escape``; the strategy markdown is escaped before the few supported
constructs are turned into tags.

Sections (V1 sections 1-10, plus the new ones marked NEW)
---------------------------------------------------------
1 header, 2 KPI cards, 3 equity vs benchmark (BEAR regime shaded when the run has a regime),
4 drawdown, 5 monthly heatmap, 6 annual returns, 7 trade analysis (2x2), 8 closed trades,
9 open positions, NEW pending trades for the latest signal, 10 strategy rules (NEW: the
rendered ``strategy.md``, the YAML, the parameter table), NEW schedule and execution, NEW cost
assumptions (a clear warning when costs are zero), notes (survivorship bias and run warnings),
NEW link to the original prompt HTML when it exists.

Excel sheets: Summary, Monthly_Portfolio, Closed_Trades, Open_Positions, Pending_Trades,
Daily_Equity, Strategy, and Universe when a universe table is available. Text cells that start
with ``=`` are stored as text, never as formulas.
"""

from __future__ import annotations

import html as htmllib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from core import paths
from core.backtest import (
    EQUITY_COLUMNS,
    OPEN_COLUMNS,
    PENDING_COLUMNS,
    SNAPSHOT_COLUMNS,
    TRADE_COLUMNS,
    BacktestResult,
)
from core.metrics import (
    MONTH_NAMES,
    Metrics,
    bear_periods,
    category_win_rates,
    compute_metrics,
    rebalance_series,
)

REPORT_HTML = "report.html"
REPORT_XLSX = "results.xlsx"
SAVED_STRATEGY_MD = "strategy.md"

ZERO_COST_WARNING = "Costs are zero - results are optimistic."
SURVIVORSHIP_NOTE = (
    "Survivorship bias: the universe is today's list of constituents (dated universe snapshots "
    "only start to accumulate from the first data update), so stocks that were dropped from the "
    "index in the past are missing, which flatters the results."
)

DARK = dict(template="plotly_dark", paper_bgcolor="#1B263B", plot_bgcolor="#0D1B2A",
            margin=dict(l=40, r=40, t=40, b=40))
EXIT_COLORS = {"SL": "#F56565", "Trail": "#ED8936", "Regime": "#9F7AEA", "Rotation": "#4299E1"}
SERIES_COLORS = ["#F5A623", "#4299E1", "#38A169", "#9F7AEA", "#ED64A6", "#ECC94B", "#4FD1C5", "#FC8181"]
BM_COLOR = "#A0AEC0"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

CSS = """
        body { background-color: #0D1B2A; color: #E2E8F0;
               font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
               margin: 0; padding: 24px; }
        .container { max-width: 1200px; margin: 0 auto; }
        .header { text-align: center; padding: 24px 0 32px 0; border-bottom: 1px solid #2D3748; margin-bottom: 32px; }
        .header h1 { margin: 0 0 8px 0; font-size: 28px; color: #FFFFFF; letter-spacing: 0.5px; }
        .header p { margin: 0; color: #A0AEC0; font-size: 15px; }
        .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 16px; margin-bottom: 32px; }
        .kpi-card { background-color: #1B263B; border: 1px solid #2D3748; border-radius: 8px; padding: 16px; text-align: center; }
        .kpi-label { font-size: 12px; color: #A0AEC0; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; }
        .kpi-value { font-size: 20px; font-weight: 700; color: #FFFFFF; }
        .kpi-highlight { color: #F5A623; }
        .section-card { background-color: #1B263B; border: 1px solid #2D3748; border-radius: 8px; padding: 20px; margin-bottom: 32px; }
        .section-title { font-size: 18px; font-weight: 600; color: #FFFFFF; margin-top: 0; margin-bottom: 16px;
                         padding-bottom: 8px; border-bottom: 1px solid #2D3748; }
        table { width: 100%; border-collapse: collapse; font-size: 13px; }
        th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #2D3748; }
        th { background-color: #162032; color: #A0AEC0; font-weight: 600; position: sticky; top: 0; }
        .table-container { max-height: 500px; overflow-y: auto; border-radius: 4px; }
        .badge { display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600;
                 background-color: #2D3748; color: #E2E8F0; }
        .rules-table td { border-bottom: 1px solid #2D3748; padding: 8px 12px; }
        .rules-table tr:nth-child(even) { background-color: #162032; }
        .notes-box { background-color: #162032; border-left: 4px solid #F5A623; padding: 12px 16px; margin-top: 16px;
                     border-radius: 4px; font-size: 13px; color: #CBD5E0; }
        .notes-box ul { margin: 6px 0 0 18px; padding: 0; }
        .warn-box { background-color: rgba(229, 62, 62, 0.15); border-left: 4px solid #E53E3E; padding: 12px 16px;
                    margin: 12px 0; border-radius: 4px; font-size: 14px; color: #FED7D7; font-weight: 600; }
        .md h3, .md h4, .md h5, .md h6 { color: #FFFFFF; margin: 16px 0 8px 0; }
        .md p, .md li { color: #CBD5E0; font-size: 14px; line-height: 1.5; }
        .md code { background-color: #162032; padding: 1px 5px; border-radius: 3px; font-size: 12px; }
        .md pre, pre.yaml { background-color: #0D1B2A; border: 1px solid #2D3748; border-radius: 4px; padding: 12px;
                            overflow-x: auto; font-size: 12px; white-space: pre-wrap; word-break: break-word; }
        .md blockquote { border-left: 3px solid #4A5568; margin: 8px 0; padding: 2px 12px; color: #A0AEC0; }
        details summary { cursor: pointer; color: #A0AEC0; font-size: 13px; margin: 10px 0; }
        a { color: #63B3ED; }
        .muted { color: #A0AEC0; font-size: 13px; }
"""


# ------------------------------------------------------------ formatting ---

def esc(x: Any) -> str:
    """HTML-escape any value (``None`` becomes the empty string)."""
    return "" if x is None else htmllib.escape(str(x), quote=True)


def _isnan(x: Any) -> bool:
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def fnum(x: Any, spec: str = ".2f", prefix: str = "", suffix: str = "") -> str:
    """Format a number, or return '' for None/NaN/non-numeric."""
    if x is None or isinstance(x, str) or _isnan(x):
        return ""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return ""
    if math.isnan(v) or math.isinf(v):
        return ""
    return f"{prefix}{v:{spec}}{suffix}"


def fdate(x: Any) -> str:
    """``YYYY-MM-DD`` for dates and date-like strings, '' for missing values."""
    if x is None or _isnan(x):
        return ""
    try:
        return str(pd.Timestamp(x).date())
    except (TypeError, ValueError):
        return str(x)


def _iso(index) -> List[str]:
    return [str(pd.Timestamp(d).date()) for d in index]


def _floats(series) -> List[Optional[float]]:
    return [None if _isnan(v) else float(v) for v in series]


# ---------------------------------------------------- minimal markdown ---

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")


def _inline(text: str) -> str:
    out = esc(text)
    out = _CODE.sub(r"<code>\1</code>", out)
    out = _BOLD.sub(r"<strong>\1</strong>", out)
    return out


def _table_cells(line: str) -> List[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def _is_table_sep(line: str) -> bool:
    cells = _table_cells(line)
    return bool(cells) and all(re.fullmatch(r":?-{1,}:?", c) for c in cells)


def render_markdown(text: str) -> str:
    """Tiny, safe markdown to HTML: headings, bullet/numbered lists, tables, code fences,
    block quotes, rules, paragraphs, ``**bold**`` and ```code```.

    Everything is escaped first; links and raw HTML are NOT interpreted, so strategy text can
    never inject markup or scripts. No markdown library is used.
    """
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: List[str] = []
    para: List[str] = []
    i = 0

    def flush_para():
        if para:
            out.append("<p>" + _inline(" ".join(s.strip() for s in para)) + "</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_para()
            i += 1
            code: List[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            out.append("<pre>" + esc("\n".join(code)) + "</pre>")
            continue
        if not stripped:
            flush_para()
            i += 1
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            flush_para()
            level = min(len(m.group(1)) + 2, 6)
            out.append(f"<h{level}>{_inline(m.group(2))}</h{level}>")
            i += 1
            continue
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            flush_para()
            out.append("<hr>")
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and _is_table_sep(lines[i + 1]):
            flush_para()
            head = _table_cells(stripped)
            i += 2
            rows: List[List[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_table_cells(lines[i]))
                i += 1
            body = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in rows)
            out.append("<table class=\"rules-table\"><thead><tr>"
                       + "".join(f"<th>{_inline(c)}</th>" for c in head)
                       + "</tr></thead><tbody>" + body + "</tbody></table>")
            continue
        m_ul = re.match(r"^[-*+]\s+(.*)$", stripped)
        m_ol = re.match(r"^\d+[.)]\s+(.*)$", stripped)
        if m_ul or m_ol:
            flush_para()
            tag = "ul" if m_ul else "ol"
            pattern = r"^[-*+]\s+(.*)$" if m_ul else r"^\d+[.)]\s+(.*)$"
            items: List[str] = []
            while i < len(lines):
                mm = re.match(pattern, lines[i].strip())
                if not mm:
                    break
                items.append(f"<li>{_inline(mm.group(1))}</li>")
                i += 1
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue
        if stripped.startswith(">"):
            flush_para()
            quote: List[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append("<blockquote>" + _inline(" ".join(quote)) + "</blockquote>")
            continue
        para.append(line)
        i += 1
    flush_para()
    return "\n".join(out)


# ------------------------------------------------------- saved run loader ---

@dataclass
class SavedRun:
    """A run loaded from its folder: result tables, strategy and the raw ``run_meta.json``."""

    run_dir: Path
    result: BacktestResult
    strategy: Any
    meta: Dict[str, Any]

    @property
    def label(self) -> str:
        return self.result.strategy_name


def resolve_run_dir(name_or_path: Union[str, Path]) -> Path:
    """A run folder given as a path, or as a folder name under ``runs/``."""
    p = Path(name_or_path)
    if p.is_dir():
        return p.resolve()
    q = paths.runs_dir() / str(name_or_path)
    if q.is_dir():
        return q.resolve()
    raise FileNotFoundError(f"run folder not found: {name_or_path} (also tried runs/{name_or_path})")


def _read_csv(path: Path, columns: List[str], dates: List[str]) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns)
    for c in dates:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def load_run(run_dir: Union[str, Path]) -> SavedRun:
    """Load a saved run folder (read-only). Needs ``equity_daily.csv`` or ``run_meta.json``."""
    d = resolve_run_dir(run_dir)
    meta_path = d / "run_meta.json"
    if not meta_path.is_file() and not (d / "equity_daily.csv").is_file():
        raise FileNotFoundError(f"{d} is not a run folder (no run_meta.json / equity_daily.csv)")
    meta: Dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    trades = _read_csv(d / "trades.csv", TRADE_COLUMNS,
                       ["entry_signal_date", "entry_date", "exit_signal_date", "exit_date"])
    snapshots = _read_csv(d / "snapshots.csv", SNAPSHOT_COLUMNS, ["signal_date", "fill_date"])
    for col in ("holdings", "exits", "entries", "pending"):
        if col in snapshots:
            snapshots[col] = snapshots[col].fillna("")
    equity = _read_csv(d / "equity_daily.csv", EQUITY_COLUMNS, ["date"])
    pending = _read_csv(d / "pending.csv", PENDING_COLUMNS, ["signal_date"])
    open_pos = _read_csv(d / "open_positions.csv", OPEN_COLUMNS, ["entry_date"])

    strategy = None
    sy = d / "strategy.yaml"
    if sy.is_file():
        from core.strategy import load_strategy
        strategy = load_strategy(sy)

    summary = meta.get("summary", {}) if isinstance(meta.get("summary"), dict) else {}
    initial = summary.get("initial_capital")
    if initial is None and strategy is not None:
        initial = strategy.capital.initial_capital
    if initial is None:
        initial = float(equity["portfolio_value"].iloc[0]) if len(equity) else 0.0
    name = meta.get("strategy") or (strategy.name if strategy is not None else d.name)
    result = BacktestResult(
        strategy_name=name, fill_mode=meta.get("fill") or (strategy.execution.fill if strategy else ""),
        start=pd.Timestamp(meta["start"]) if meta.get("start") else None,
        end=pd.Timestamp(meta["end"]) if meta.get("end") else None,
        initial_capital=float(initial), trades=trades, snapshots=snapshots, equity_daily=equity,
        pending=pending, open_positions=open_pos, warnings=list(meta.get("warnings", []) or []),
    )
    return SavedRun(run_dir=d, result=result, strategy=strategy, meta=meta)


# --------------------------------------------------------- plotly helpers ---

class _Figures:
    """Renders figures to HTML divs; the first one carries the inline plotly.js bundle (like V1)."""

    def __init__(self) -> None:
        try:
            import plotly.io as pio  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised only where plotly is missing
            raise ImportError("plotly is required to build the HTML report (pip install plotly)") from exc
        self._first = True

    def div(self, fig) -> str:
        import plotly.io as pio

        include = bool(self._first)
        self._first = False
        return pio.to_html(fig, full_html=False, include_plotlyjs=include,
                           config={"displaylogo": False, "responsive": True})


def _title(text: str) -> dict:
    return dict(text=text, font=dict(size=16, color="#FFFFFF"))


def equity_figure(equity: pd.DataFrame, name: str, bm_name: str, bear: List[tuple]):
    import plotly.graph_objects as go

    fig = go.Figure()
    x = _iso(equity["date"]) if len(equity) else []
    fig.add_trace(go.Scatter(x=x, y=_floats(equity["norm_port"]) if len(equity) else [], mode="lines",
                             name=name, line=dict(color="#F5A623", width=2.5)))
    if len(equity) and "norm_bm" in equity and pd.to_numeric(equity["norm_bm"], errors="coerce").notna().any():
        fig.add_trace(go.Scatter(x=x, y=_floats(equity["norm_bm"]), mode="lines", name=bm_name,
                                 line=dict(color=BM_COLOR, width=1.8, dash="dash")))
    if bear:
        for a, b in bear:
            fig.add_shape(type="rect", xref="x", yref="paper", x0=str(pd.Timestamp(a).date()),
                          x1=str(pd.Timestamp(b).date()), y0=0, y1=1,
                          fillcolor="rgba(229, 62, 62, 0.20)", line=dict(width=0), layer="below")
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="BEAR regime",
                                 marker=dict(size=12, color="rgba(229, 62, 62, 0.45)", symbol="square")))
    fig.update_layout(
        **DARK, title=_title(f"Portfolio Value Growth vs {bm_name} (Base = 100)"),
        xaxis=dict(gridcolor="#2D3748", title="Date"), yaxis=dict(gridcolor="#2D3748", title="Normalised Equity"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def drawdown_figure(dd: pd.Series, max_dd: float, title: str = "Daily Drawdown Curve (%)"):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=_iso(dd.index), y=_floats(dd), mode="lines", name="Drawdown %",
                             fill="tozeroy", line=dict(color="#E53E3E", width=1.5),
                             fillcolor="rgba(229, 62, 62, 0.25)"))
    if max_dd < 0:
        fig.add_hline(y=max_dd, line_dash="dash", line_color="#FC8181",
                      annotation_text=f"Max Daily DD: {max_dd:.2f}%", annotation_position="bottom right")
    fig.update_layout(**DARK, title=_title(title), xaxis=dict(gridcolor="#2D3748", title="Date"),
                      yaxis=dict(gridcolor="#2D3748", title="Drawdown %", range=[min(max_dd * 1.15, -5), 2]))
    return fig


def heatmap_figure(table: pd.DataFrame):
    import plotly.graph_objects as go

    years = [str(y) for y in table.index]
    z, text = [], []
    for y in table.index:
        row, trow = [], []
        for mth in range(1, 13):
            v = table.at[y, mth] if mth in table.columns else float("nan")
            if _isnan(v):
                row.append(None)
                trow.append("")
            else:
                row.append(float(v))
                trow.append(f"{float(v):+.1f}%")
        z.append(row)
        text.append(trow)
    fig = go.Figure(data=go.Heatmap(
        z=z, x=MONTH_NAMES, y=years, text=text, texttemplate="%{text}", textfont={"size": 11, "color": "#FFFFFF"},
        colorscale=[[0.0, "#9B2C2C"], [0.45, "#E53E3E"], [0.5, "#2D3748"], [0.55, "#38A169"], [1.0, "#22543D"]],
        zmid=0, colorbar=dict(title="Return %"),
    ))
    fig.update_layout(**DARK, title=_title("Monthly Returns Heatmap (%)"), xaxis=dict(title="Month"),
                      yaxis=dict(title="Year", autorange="reversed"))
    return fig


def annual_figure(annual: pd.DataFrame):
    import plotly.graph_objects as go

    vals = _floats(annual["return_pct"]) if len(annual) else []
    fig = go.Figure(data=[go.Bar(
        x=[str(y) for y in annual["year"]] if len(annual) else [], y=vals,
        marker_color=["#38A169" if (v or 0) >= 0 else "#E53E3E" for v in vals],
        text=["" if v is None else f"{v:+.1f}%" for v in vals], textposition="auto",
    )])
    fig.update_layout(**DARK, title=_title("Annual Returns (%)"), xaxis=dict(title="Year"),
                      yaxis=dict(gridcolor="#2D3748", title="Return %"))
    return fig


def trades_figure(trades: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("PnL % Distribution", "Hold Duration (Days)", "Exit Reason Breakdown",
                        "Win Rate by Category (top 15 by trades)"),
        specs=[[{"type": "xy"}, {"type": "xy"}], [{"type": "domain"}, {"type": "xy"}]],
    )
    if len(trades):
        pnl = pd.to_numeric(trades["pnl_pct"], errors="coerce")
        pnl_abs = pd.to_numeric(trades["pnl_inr"], errors="coerce")
        fig.add_trace(go.Histogram(x=_floats(pnl[pnl_abs > 0]), name="Profit", marker_color="#38A169", opacity=0.8), row=1, col=1)
        fig.add_trace(go.Histogram(x=_floats(pnl[~(pnl_abs > 0)]), name="Loss", marker_color="#E53E3E", opacity=0.8), row=1, col=1)
        fig.add_trace(go.Histogram(x=_floats(pd.to_numeric(trades["hold_days"], errors="coerce")),
                                   name="Hold Days", marker_color="#3182CE"), row=1, col=2)
        counts = trades["exit_reason"].fillna("").astype(str).value_counts()
        fig.add_trace(go.Pie(labels=[str(k) for k in counts.index], values=[int(v) for v in counts.values], hole=0.4,
                             marker=dict(colors=[EXIT_COLORS.get(str(k), "#718096") for k in counts.index])), row=2, col=1)
        cat = category_win_rates(trades)
        fig.add_trace(go.Bar(x=[str(c) for c in cat["category"]], y=_floats(cat["win_rate"]), marker_color="#805AD5",
                             text=[f"{v:.0f}%" for v in cat["win_rate"]], textposition="auto"), row=2, col=2)
    else:
        fig.add_annotation(text="No closed trades", xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=18, color="#A0AEC0"))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#1B263B", plot_bgcolor="#0D1B2A",
                      margin=dict(l=40, r=40, t=50, b=40), showlegend=False, height=750)
    return fig


# ------------------------------------------------------------ html parts ---

def _cell_row(cells: List[str], style: str = "") -> str:
    st = f' style="{style}"' if style else ""
    return f"<tr{st}>" + "".join(cells) + "</tr>"


def _td(value: Any, raw: bool = False, style: str = "") -> str:
    st = f' style="{style}"' if style else ""
    return f"<td{st}>{value if raw else esc(value)}</td>"


def closed_trades_rows(trades: pd.DataFrame) -> str:
    if len(trades) == 0:
        return ""
    rows = []
    t = trades.sort_values("exit_date", ascending=False)
    for r in t.to_dict("records"):
        prof = (float(r["pnl_inr"]) if not _isnan(r["pnl_inr"]) else 0.0) > 0
        bg = "background-color: rgba(56, 161, 105, 0.15);" if prof else "background-color: rgba(229, 62, 62, 0.15);"
        col = "color: #68D391; font-weight: bold;" if prof else "color: #FC8181; font-weight: bold;"
        rows.append(_cell_row([
            _td(fnum(r["trade_id"], ".0f")),
            _td(f"<strong>{esc(r['symbol'])}</strong>", raw=True),
            _td(r.get("category")),
            _td(fdate(r["entry_date"])), _td(fdate(r["exit_date"])),
            _td(fnum(r["entry_price"], ".2f", "₹")), _td(fnum(r["exit_price"], ".2f", "₹")),
            _td(fnum(r["qty"], ",.0f")), _td(fnum(r["cost"], ",.0f", "₹")), _td(fnum(r["proceeds"], ",.0f", "₹")),
            _td(fnum(r["pnl_inr"], "+,.0f", "₹"), style=col), _td(fnum(r["pnl_pct"], "+.2f", "", "%"), style=col),
            _td(fnum(r["hold_days"], ".0f")), _td(fnum(r["peak_price"], ".2f", "₹")),
            _td(f"<span class=\"badge\">{esc(r['exit_reason'])}</span>", raw=True),
            _td(fnum(r.get("costs_paid"), ",.0f", "₹")),
        ], bg))
    return "\n".join(rows)


def open_positions_rows(open_pos: pd.DataFrame) -> str:
    rows = []
    for r in open_pos.to_dict("records"):
        v = r["unrealised_pnl_inr"]
        prof = (float(v) if not _isnan(v) else 0.0) >= 0
        bg = "background-color: rgba(56, 161, 105, 0.15);" if prof else "background-color: rgba(229, 62, 62, 0.15);"
        col = "color: #68D391; font-weight: bold;" if prof else "color: #FC8181; font-weight: bold;"
        rows.append(_cell_row([
            _td(f"<strong>{esc(r['symbol'])}</strong>", raw=True), _td(r.get("category")),
            _td(fdate(r["entry_date"])), _td(fnum(r["entry_price"], ".2f", "₹")),
            _td(fnum(r["current_price"], ".2f", "₹")), _td(fnum(r["qty"], ",.0f")),
            _td(fnum(r["cost"], ",.0f", "₹")), _td(fnum(r["current_value"], ",.0f", "₹")),
            _td(fnum(v, "+,.0f", "₹"), style=col), _td(fnum(r["unrealised_pnl_pct"], "+.2f", "", "%"), style=col),
            _td(fnum(r["hold_days"], ".0f")),
        ], bg))
    return "\n".join(rows)


def pending_rows(pending: pd.DataFrame) -> str:
    rows = []
    for r in pending.to_dict("records"):
        buy = str(r["action"]) == "BUY"
        col = "color: #68D391; font-weight: bold;" if buy else "color: #FC8181; font-weight: bold;"
        rows.append(_cell_row([
            _td(fdate(r["signal_date"])), _td(f"<strong>{esc(r['symbol'])}</strong>", raw=True),
            _td(r["action"], style=col), _td(r["reason"]), _td(fnum(r["rank"], ".0f")),
            _td(fnum(r["score"], ".2f")), _td(fnum(r["ref_price"], ".2f", "₹")), _td(fnum(r["qty"], ",.0f")),
        ]))
    return "\n".join(rows)


def _block_text(spec) -> str:
    params = ", ".join(f"{k}={v}" for k, v in dict(spec.params).items())
    return f"{spec.name}({params})"


def rules_rows(strategy, result: BacktestResult, meta: Dict[str, Any]) -> List[tuple]:
    """Rows of the parameter table (label, value), all plain text (escaped when rendered)."""
    cap = strategy.capital
    uni = strategy.universe
    if isinstance(uni, tuple):
        uni_text = f"{len(uni)} listed symbols"
    else:
        uni_text = f"{uni} universe"
    loaded = meta.get("symbols_loaded")
    if loaded:
        uni_text += f"; {loaded} symbols had price data in this run"
    rank_exit = next((e.params.get("rank_exit") for e in strategy.exits if e.name == "rank_rotation"), None)
    rows = [
        ("Universe", uni_text),
        ("Benchmark", strategy.benchmark),
        ("Holdings (N)", f"Up to {cap.n_hold} stocks, {cap.sizing} (1/{cap.n_hold} of the sizing base per new entry; "
                         "existing holdings drift and are never topped up)"),
        ("Initial capital", f"₹{cap.initial_capital:,.0f}"),
        ("Score", _block_text(strategy.score)),
        ("Entry filters (entries only)", "; ".join(_block_text(f) for f in strategy.entry_filters) or "None"),
        ("Exits (priority order)", " > ".join(_block_text(e) for e in strategy.exits) or "None"),
    ]
    if rank_exit is not None:
        rows.append(("Exit rank threshold", f"Sell if the rank in the eligible pool is > {rank_exit}"))
    if strategy.regime is not None:
        rg = strategy.regime
        rows.append(("Regime filter", f"{rg.block}({', '.join(f'{k}={v}' for k, v in rg.params.items())}); "
                                      f"exit all in BEAR: {rg.exit_all}; skip entries in BEAR: {rg.skip_entries}"))
    else:
        rows.append(("Regime filter", "None"))
    rows.append(("Cash interest rate", f"{strategy.cash_rate * 100:.1f}% per annum on uninvested cash"))
    return rows


def schedule_text(strategy) -> str:
    s = strategy.schedule
    freq = s.frequency
    if freq == "monthly":
        return "Monthly: first trading day of each calendar month"
    day = WEEKDAYS[s.weekday] if s.weekday is not None and 0 <= s.weekday <= 6 else "Friday"
    if freq == "weekly":
        return f"Weekly on {day} (on an exchange holiday the previous trading day is used)"
    anchor = f", anchored to {s.anchor}" if s.anchor else ""
    return f"Bi-weekly on {day}{anchor} (on an exchange holiday the previous trading day is used)"


def execution_text(fill_mode: str) -> str:
    if fill_mode == "next_open":
        return ("Signals are computed on the close of the rebalance day; orders are filled at the OPEN of the next "
                "trading day. This matches how you trade: the alert goes out in the evening and orders are placed "
                "the next morning.")
    return ("Signals are computed on the close of the rebalance day and filled at that SAME close (V1 parity mode). "
            "This is optimistic: in practice you cannot trade at the close price you used for the signal.")


def costs_rows(strategy) -> List[tuple]:
    c = strategy.costs
    return [
        ("Brokerage", f"{c.brokerage_pct * 100:.4f}% of traded value, each side"),
        ("STT / taxes on trades", f"{c.stt_pct * 100:.4f}% of traded value, each side"),
        ("Other charges", f"{c.other_pct * 100:.4f}% of traded value, each side"),
        ("Slippage", f"{c.slippage_pct * 100:.4f}% against you on every fill (BUY higher, SELL lower)"),
    ]


def costs_are_zero(strategy) -> bool:
    c = strategy.costs
    return (c.brokerage_pct + c.stt_pct + c.slippage_pct + c.other_pct) == 0


def _kv_table(rows: List[tuple], raw_values: bool = False) -> str:
    body = "".join(
        f"<tr><td><strong>{esc(k)}</strong></td><td>{v if raw_values else esc(v)}</td></tr>" for k, v in rows)
    return f"<table class=\"rules-table\"><tbody>{body}</tbody></table>"


def kpi_cards(m: Metrics) -> str:
    alpha = m.alpha_pct
    alpha_color = "#68D391" if (alpha or 0) >= 0 else "#FC8181"
    cards = [
        ("CAGR", f"<div class=\"kpi-value kpi-highlight\">{m.cagr_pct:.2f}%</div>"),
        ("Max DD", f"<div class=\"kpi-value\" style=\"color: #FC8181;\">{m.max_dd_pct:.2f}%</div>"),
        ("Sharpe", f"<div class=\"kpi-value\">{m.sharpe:.2f}</div>"),
        ("Sortino", f"<div class=\"kpi-value\">{m.sortino:.2f}</div>"),
        ("Calmar", f"<div class=\"kpi-value\">{m.calmar:.2f}</div>"),
        ("Trade WR", f"<div class=\"kpi-value\">{m.trade_win_rate_pct:.1f}%</div>"),
        ("Alpha", (f"<div class=\"kpi-value\" style=\"color: {alpha_color};\">{alpha:+.2f}%</div>"
                   if alpha is not None else "<div class=\"kpi-value\">n/a</div>")),
        ("Final Value", f"<div class=\"kpi-value\" style=\"font-size: 16px;\">₹{m.final_value:,.0f}</div>"),
        ("Volatility", f"<div class=\"kpi-value\">{m.volatility_pct:.2f}%</div>"),
        ("Trades", f"<div class=\"kpi-value\">{m.n_trades}</div>"),
        ("Profit Factor", f"<div class=\"kpi-value\">{'n/a' if m.profit_factor is None else f'{m.profit_factor:.2f}'}</div>"),
        ("Avg Hold Days", f"<div class=\"kpi-value\">{m.avg_hold_days:.0f}</div>"),
        ("Costs Paid", f"<div class=\"kpi-value\" style=\"font-size: 16px;\">₹{m.total_costs:,.0f}</div>"),
        ("Turnover / yr", f"<div class=\"kpi-value\">{m.turnover_pct:.0f}%</div>"),
        ("Benchmark CAGR", f"<div class=\"kpi-value\">{'n/a' if m.bm_cagr_pct is None else f'{m.bm_cagr_pct:.2f}%'}</div>"),
    ]
    if m.regime_enabled:
        cards.append(("BEAR Months", f"<div class=\"kpi-value\">{m.bear_months}</div>"))
    return "\n".join(
        f"            <div class=\"kpi-card\"><div class=\"kpi-label\">{esc(lbl)}</div>{val}</div>" for lbl, val in cards)


def relative_link(from_dir: Path, target: Path) -> Optional[str]:
    """Relative path (POSIX separators) from a folder to a file, or ``None`` if there is none."""
    try:
        return Path(os.path.relpath(str(target), str(from_dir))).as_posix()
    except ValueError:  # different drives on Windows
        return None


# ------------------------------------------------------------- resources ---

def _find_strategy_md(strategy, out_dir: Path) -> Optional[Path]:
    cands = [out_dir / SAVED_STRATEGY_MD]
    src = getattr(strategy, "source_path", None)
    if src is not None:
        cands.append(Path(src).parent / "strategy.md")
    cands.append(paths.strategy_dir(strategy.name) / "strategy.md")
    return next((c for c in cands if c.is_file()), None)


def _find_prompt(strategy, out_dir: Path) -> Optional[Path]:
    cands = []
    src = getattr(strategy, "source_path", None)
    if src is not None:
        cands.append(Path(src).parent / "prompt.html")
    cands.append(paths.strategy_dir(strategy.name) / "prompt.html")
    return next((c for c in cands if c.is_file()), None)


def _strategy_yaml_text(strategy, out_dir: Path) -> str:
    saved = out_dir / "strategy.yaml"
    if saved.is_file():
        return saved.read_text(encoding="utf-8")
    import yaml

    return yaml.safe_dump(strategy.to_dict(), sort_keys=False)


# ----------------------------------------------------------------- excel ---

def _dates_to_str(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df:
            df[c] = df[c].map(fdate)
    return df


def summary_frame(m: Metrics, strategy, result: BacktestResult) -> pd.DataFrame:
    rows: List[tuple] = [
        ("Strategy", result.strategy_name), ("Fill", result.fill_mode),
        ("Period", f"{fdate(m.start_date)} to {fdate(m.end_date)}"),
        ("Initial_Capital", m.initial_capital), ("Final_Value", round(m.final_value, 2)),
        ("CAGR%", round(m.cagr_pct, 2)), ("MaxDD%", round(m.max_dd_pct, 2)),
        ("MaxDD_Peak_Date", fdate(m.max_dd_peak_date)), ("MaxDD_Trough_Date", fdate(m.max_dd_trough_date)),
        ("MaxDD_Recovery_Date", fdate(m.max_dd_recovery_date)),
        ("MaxDD_Rebalance%", round(m.max_dd_monthly_pct, 2)),
        ("Sharpe", round(m.sharpe, 2)), ("Sortino", round(m.sortino, 2)), ("Calmar", round(m.calmar, 2)),
        ("Volatility%", round(m.volatility_pct, 2)), ("WinRate_M%", round(m.win_rate_m_pct, 2)),
        ("BM_CAGR%", None if m.bm_cagr_pct is None else round(m.bm_cagr_pct, 2)),
        ("BM_MaxDD%", None if m.bm_max_dd_pct is None else round(m.bm_max_dd_pct, 2)),
        ("Alpha%", None if m.alpha_pct is None else round(m.alpha_pct, 2)),
        ("N_Trades", m.n_trades), ("Trade_WR%", round(m.trade_win_rate_pct, 2)),
        ("Avg_Win%", round(m.avg_win_pct, 2)), ("Avg_Loss%", round(m.avg_loss_pct, 2)),
        ("Profit_Factor", None if m.profit_factor is None else round(m.profit_factor, 2)),
        ("Avg_Hold_Days", round(m.avg_hold_days, 1)), ("Avg_PnL%", round(m.avg_pnl_pct, 2)),
        ("Best_Trade%", round(m.best_trade_pct, 2)), ("Worst_Trade%", round(m.worst_trade_pct, 2)),
        ("Avg_N_Held", round(m.avg_n_held, 2)),
        ("Exit_SL", m.exit_sl), ("Exit_Trail", m.exit_trail), ("Exit_Regime", m.exit_regime),
        ("Exit_Rotation", m.exit_rotation),
        ("Total_Costs", round(m.total_costs, 2)), ("Turnover%_per_year", round(m.turnover_pct, 1)),
    ]
    if m.regime_enabled:
        rows += [("Bear_Rebalances", m.bear_rebalances), ("Bear_Months", m.bear_months)]
    if strategy is not None and costs_are_zero(strategy):
        rows.append(("Costs_Note", ZERO_COST_WARNING))
    rows.append(("---", "---"))
    for _, r in m.annual_returns.iterrows():
        rows.append((f"Year {int(r['year'])} Return%", round(float(r["return_pct"]), 2)))
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def write_excel(path: Path, result: BacktestResult, strategy, m: Metrics, yaml_text: str,
                universe: Optional[pd.DataFrame] = None) -> Path:
    """Write ``results.xlsx`` (sheets listed in the module docstring)."""
    rb = rebalance_series(result.snapshots, result.initial_capital)
    def r2(col):
        return pd.to_numeric(rb[col], errors="coerce").round(2)   # also works on an empty table

    monthly_export = pd.DataFrame({
        "rebal_date": rb["date"].map(fdate), "month_label": rb["month_label"],
        "portfolio_value": r2("portfolio_value"), "cash": r2("cash"), "n_held": rb["n_held"],
        "return%": r2("return_pct"), "cumulative_return%": r2("cumulative_pct"),
        "drawdown%": r2("drawdown_pct"), "regime": rb["regime"], "holdings": rb["holdings"],
        "exits": rb["exits"], "entries": rb["entries"],
    })
    trades = result.trades.reindex(columns=TRADE_COLUMNS)
    if len(trades):
        trades = trades.sort_values("exit_date")
    trades = _dates_to_str(trades, ["entry_signal_date", "entry_date", "exit_signal_date", "exit_date"])
    open_pos = _dates_to_str(result.open_positions.reindex(columns=OPEN_COLUMNS), ["entry_date"])
    pending = _dates_to_str(result.pending.reindex(columns=PENDING_COLUMNS), ["signal_date"])
    equity = _dates_to_str(result.equity_daily.reindex(columns=EQUITY_COLUMNS), ["date"])
    strategy_sheet = pd.DataFrame({"strategy.yaml": yaml_text.splitlines() or [""]})

    uni_sheet = None
    if universe is not None and len(universe):
        uni_sheet = universe.copy()
    elif strategy is not None and isinstance(strategy.universe, tuple):
        uni_sheet = pd.DataFrame({"Symbol": list(strategy.universe)})

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary_frame(m, strategy, result).to_excel(writer, sheet_name="Summary", index=False)
        monthly_export.to_excel(writer, sheet_name="Monthly_Portfolio", index=False)
        trades.to_excel(writer, sheet_name="Closed_Trades", index=False)
        open_pos.to_excel(writer, sheet_name="Open_Positions", index=False)
        pending.to_excel(writer, sheet_name="Pending_Trades", index=False)
        equity.to_excel(writer, sheet_name="Daily_Equity", index=False)
        strategy_sheet.to_excel(writer, sheet_name="Strategy", index=False)
        if uni_sheet is not None:
            uni_sheet.to_excel(writer, sheet_name="Universe", index=False)
    _style_workbook(path)
    return path


def _style_workbook(path: Path) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill

    wb = load_workbook(path)
    green = PatternFill(start_color="D4EDDA", end_color="D4EDDA", fill_type="solid")
    red = PatternFill(start_color="F8D7DA", end_color="F8D7DA", fill_type="solid")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.font = Font(bold=True)
        widths: Dict[int, int] = {}
        for row in ws.iter_rows():
            for cell in row:
                if cell.data_type == "f":  # text such as '=1+1' must stay text, never a formula
                    cell.data_type = "s"
                if cell.value is not None and cell.row <= 200:
                    widths[cell.column] = max(widths.get(cell.column, 0), len(str(cell.value)))
        for col, w in widths.items():
            ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = min(max(w + 2, 10), 60)
    if "Closed_Trades" in wb.sheetnames:
        ws = wb["Closed_Trades"]
        headers = [c.value for c in ws[1]]
        if "pnl_inr" in headers:
            idx = headers.index("pnl_inr") + 1
            for r in range(2, ws.max_row + 1):
                v = ws.cell(row=r, column=idx).value
                if isinstance(v, (int, float)):
                    fill = green if v > 0 else red
                    for c in range(1, len(headers) + 1):
                        ws.cell(row=r, column=c).fill = fill
    wb.save(path)


# ------------------------------------------------------------------ html ---

def _section(inner: str, title: Optional[str] = None, anchor: Optional[str] = None) -> str:
    head = f"<h2 class=\"section-title\">{esc(title)}</h2>" if title else ""
    aid = f" id=\"{esc(anchor)}\"" if anchor else ""
    return f"<div class=\"section-card\"{aid}>{head}{inner}</div>"


def build_html(result: BacktestResult, strategy, m: Metrics, out_dir: Path,
               strategy_md: Union[str, Path, None] = None,
               prompt_html_path: Union[str, Path, None] = None,
               meta: Optional[Dict[str, Any]] = None) -> str:
    meta = meta or {}
    figs = _Figures()
    name = strategy.name
    bm_name = strategy.benchmark
    eq = result.equity_daily
    bear = bear_periods(result.snapshots, end=m.end_date) if m.regime_enabled else []

    equity_div = figs.div(equity_figure(eq, name, bm_name, bear))
    dd_div = figs.div(drawdown_figure(m.drawdown, m.max_dd_pct))
    heat_div = figs.div(heatmap_figure(m.monthly_returns))
    annual_div = figs.div(annual_figure(m.annual_returns))
    trades_div = figs.div(trades_figure(result.trades))

    # ---- header
    n_hold = strategy.capital.n_hold
    rank_exit = next((e.params.get("rank_exit") for e in strategy.exits if e.name == "rank_rotation"), None)
    uni = strategy.universe if isinstance(strategy.universe, str) else f"{len(strategy.universe)} symbols"
    parts = [esc(f"Period: {fdate(m.start_date)} to {fdate(m.end_date)}"),
             esc(f"Initial Capital: ₹{result.initial_capital:,.0f}"),
             esc(f"Universe: {meta['symbols_loaded']} symbols loaded" if meta.get("symbols_loaded") else f"Universe: {uni}"),
             esc(f"Hold {n_hold}") + (f", exit rank &gt; {esc(rank_exit)}" if rank_exit is not None else ""),
             esc(f"{strategy.schedule.frequency} rebalance"),
             esc(f"fills: {result.fill_mode}"),
             "regime filter on" if strategy.regime is not None else "no regime filter"]
    ts = meta.get("timestamp")
    header_sub = " &nbsp;|&nbsp; ".join(parts)
    if ts:
        header_sub += f"<br><span class=\"muted\">Run: {esc(ts)} &nbsp;|&nbsp; folder: {esc(out_dir.name)}</span>"

    # ---- tables
    closed = closed_trades_rows(result.trades)
    closed_html = closed if closed else "<tr><td colspan='16' style='text-align:center;'>No closed trades.</td></tr>"
    openr = open_positions_rows(result.open_positions)
    open_html = openr if openr else "<tr><td colspan='11' style='text-align:center;'>No open positions.</td></tr>"
    last_date = fdate(m.end_date)

    # ---- pending
    if len(result.pending):
        sig = fdate(result.pending["signal_date"].iloc[0])
        pend_inner = (
            f"<p class=\"muted\">Signal date {esc(sig)}. These actions come from the latest signal and were NOT "
            "executed inside the backtest window (the fill date is after the window or not yet known). "
            "They would be placed on the next trading day.</p>"
            "<div class=\"table-container\"><table><thead><tr><th>Signal Date</th><th>Symbol</th><th>Action</th>"
            "<th>Reason</th><th>Rank</th><th>Score</th><th>Ref Price ₹</th><th>Qty</th></tr></thead><tbody>"
            f"{pending_rows(result.pending)}</tbody></table></div>")
    else:
        pend_inner = ("<p class=\"muted\">No pending trades: the last signal was filled inside the backtest window "
                      "(or the strategy took no action).</p>")

    # ---- rules, schedule, costs
    md_text: Optional[str] = None
    if isinstance(strategy_md, Path):
        md_text = strategy_md.read_text(encoding="utf-8") if strategy_md.is_file() else None
    elif isinstance(strategy_md, str):
        md_text = strategy_md
    else:
        found = _find_strategy_md(strategy, out_dir)
        md_text = found.read_text(encoding="utf-8") if found else None
    yaml_text = _strategy_yaml_text(strategy, out_dir)
    if md_text:
        md_html = f"<div class=\"md\">{render_markdown(md_text)}</div>"
    else:
        md_html = "<p class=\"muted\">No strategy.md was found for this strategy; the YAML definition is shown below.</p>"
    rules_inner = (
        md_html
        + "<h3 style=\"color:#A0AEC0; font-size:14px; margin-top:24px;\">Parameters used in this run</h3>"
        + _kv_table(rules_rows(strategy, result, meta))
        + f"<details><summary>strategy.yaml used for this run</summary><pre class=\"yaml\">{esc(yaml_text)}</pre></details>"
    )

    fill_cfg = strategy.execution.fill
    exec_rows = [
        ("Rebalance schedule", schedule_text(strategy)),
        ("Signal", "Computed on the CLOSE of the rebalance day (stops, trailing stops, rank exits and regime are "
                   "checked on rebalance dates only)"),
        ("Fill model used", f"{result.fill_mode}" + (f" (the YAML says {fill_cfg}; overridden for this run)"
                                                      if fill_cfg != result.fill_mode else "")),
        ("Execution", execution_text(result.fill_mode)),
        ("Cash", f"Uninvested cash earns {strategy.cash_rate * 100:.1f}% per annum (simple interest between events)"),
    ]
    sched_inner = _kv_table(exec_rows)

    zero = costs_are_zero(strategy)
    cost_inner = ""
    if zero:
        cost_inner += f"<div class=\"warn-box\">{esc(ZERO_COST_WARNING)}</div>"
    cost_inner += _kv_table(costs_rows(strategy))
    cost_inner += (f"<p class=\"muted\">Costs paid on the {m.n_trades} closed trades: ₹{m.total_costs:,.0f} "
                   f"({m.total_costs / result.initial_capital * 100:.2f}% of initial capital). "
                   f"Turnover: {m.turnover_pct:.0f}% of average equity per year.</p>"
                   if result.initial_capital else "")
    cost_inner += ("<p class=\"muted\">Cost values are assumptions to be confirmed with your actual broker and tax "
                   "situation; capital-gains tax is not modelled.</p>")

    # ---- notes
    notes = [SURVIVORSHIP_NOTE]
    for n in (meta.get("data_notes") or []):
        notes.append(f"Data note: {n}")
    if zero:
        notes.append(ZERO_COST_WARNING + " No brokerage, taxes or slippage are modelled.")
    notes.append("Stop loss, trailing stop, rank and regime exits are checked only on rebalance dates.")
    notes.append("The entry filters (52-week high, monthly RSI, DMA) apply to new entries only, not to exits.")
    notes.extend(m.warnings)
    warns = list(result.warnings)
    shown = warns[:20]
    notes_html = "<ul>" + "".join(f"<li>{esc(n)}</li>" for n in notes) + "</ul>"
    if shown:
        notes_html += ("<p class=\"muted\" style=\"margin-top:10px;\">Backtest warnings"
                       + (f" (first 20 of {len(warns)})" if len(warns) > 20 else "") + ":</p><ul>"
                       + "".join(f"<li>{esc(w)}</li>" for w in shown) + "</ul>")
    notes_inner = f"<div class=\"notes-box\"><strong>Notes</strong>{notes_html}</div>"

    # ---- prompt link
    prompt_inner = ""
    if prompt_html_path is not None:
        prompt = Path(prompt_html_path)
        prompt = prompt if prompt.is_file() else None
    else:
        prompt = _find_prompt(strategy, out_dir)
    if prompt is not None:
        rel = relative_link(out_dir, prompt)
        link = f"<a href=\"{esc(rel)}\">{esc(rel)}</a>" if rel else esc(prompt.name)
        prompt_inner = _section(
            f"<p>The original prompt that defined this strategy: {link}</p>"
            "<p class=\"muted\">Relative link; the file is not copied into this run folder, so the link "
            "works only while the folder layout is unchanged.</p>", "Original prompt")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{esc(name)} - Backtest Report</title>
    <style>{CSS}</style>
</head>
<body>
    <div class="container">
        <!-- SECTION 1: HEADER -->
        <div class="header">
            <h1>{esc(name)} &mdash; Backtest Report</h1>
            <p>{header_sub}</p>
        </div>

        <!-- SECTION 2: KPI CARDS -->
        <div class="kpi-grid">
{kpi_cards(m)}
        </div>
{('        <div class="warn-box">' + esc(ZERO_COST_WARNING) + '</div>') if zero else ''}

        <!-- SECTION 3: PORTFOLIO VALUE CURVE -->
        <div class="section-card" id="equity">{equity_div}</div>

        <!-- SECTION 4: DRAWDOWN CURVE -->
        <div class="section-card" id="drawdown">{dd_div}</div>

        <!-- SECTION 5: MONTHLY RETURNS HEATMAP -->
        <div class="section-card" id="heatmap">{heat_div}</div>

        <!-- SECTION 6: ANNUAL RETURNS -->
        <div class="section-card" id="annual">{annual_div}</div>

        <!-- SECTION 7: TRADE ANALYSIS -->
        <div class="section-card" id="trade-analysis">{trades_div}</div>

        <!-- SECTION 8: CLOSED TRADES TABLE -->
        <div class="section-card" id="closed-trades">
            <h2 class="section-title">Closed Trades History ({m.n_trades} trades)</h2>
            <div class="table-container">
                <table>
                    <thead>
                        <tr>
                            <th>#</th><th>Symbol</th><th>Category</th><th>Entry Date</th><th>Exit Date</th>
                            <th>Entry ₹</th><th>Exit ₹</th><th>Qty</th><th>Cost ₹</th><th>Proceeds ₹</th>
                            <th>PnL ₹</th><th>PnL %</th><th>Hold Days</th><th>Peak ₹</th><th>Exit Reason</th><th>Costs ₹</th>
                        </tr>
                    </thead>
                    <tbody>
{closed_html}
                    </tbody>
                </table>
            </div>
        </div>

        <!-- SECTION 9: OPEN POSITIONS TABLE -->
        <div class="section-card" id="open-positions">
            <h2 class="section-title">Open Positions as of {esc(last_date)} ({len(result.open_positions)} holdings)</h2>
            <div class="table-container">
                <table>
                    <thead>
                        <tr>
                            <th>Symbol</th><th>Category</th><th>Entry Date</th><th>Entry ₹</th><th>Current ₹</th>
                            <th>Qty</th><th>Cost ₹</th><th>Current Val ₹</th><th>Unrealised PnL ₹</th>
                            <th>Unrealised PnL %</th><th>Hold Days</th>
                        </tr>
                    </thead>
                    <tbody>
{open_html}
                    </tbody>
                </table>
            </div>
        </div>

        <!-- NEW: PENDING TRADES FOR THE LATEST SIGNAL -->
        {_section(pend_inner, f"Pending trades for the latest signal ({len(result.pending)} actions)", "pending-trades")}

        <!-- SECTION 10: STRATEGY RULES, SCHEDULE, COSTS AND NOTES -->
        {_section(rules_inner, "Strategy rules", "strategy-rules")}
        {_section(sched_inner, "Schedule and execution", "schedule-execution")}
        {_section(cost_inner, "Cost assumptions", "cost-assumptions")}
        {_section(notes_inner, "Notes and limitations", "notes")}
        {prompt_inner}
    </div>
</body>
</html>
"""
    return html


# ------------------------------------------------------------- public API ---

@dataclass
class ReportOutput:
    html_path: Path
    xlsx_path: Path
    metrics: Metrics


def build_report(result: BacktestResult, strategy, out_dir: Union[str, Path],
                 strategy_md: Union[str, Path, None] = None,
                 prompt_html_path: Union[str, Path, None] = None,
                 run_meta: Optional[Dict[str, Any]] = None,
                 universe: Optional[pd.DataFrame] = None) -> ReportOutput:
    """Write ``report.html`` and ``results.xlsx`` into ``out_dir`` (created if needed).

    ``strategy_md``: a ``Path`` to the strategy's ``strategy.md``, or the markdown text itself
    (a plain string). When ``None`` it is looked for in ``out_dir/strategy.md``, next to the
    strategy YAML and in ``strategies/<name>/``. A found file is copied to
    ``out_dir/strategy.md`` so a later rebuild shows the rules as they were for this run.
    ``prompt_html_path``: path to the original prompt HTML (default ``strategies/<name>/prompt.html``
    when it exists); the report links to it relatively and does not copy it.
    ``run_meta``: the dict from ``run_meta.json`` (timestamp, symbols loaded, data notes).
    ``universe``: optional DataFrame for the ``Universe`` sheet.
    Existing ``report.html`` / ``results.xlsx`` in ``out_dir`` are replaced; nothing else is touched.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = compute_metrics(result.equity_daily, result.trades, result.snapshots,
                        initial_capital=result.initial_capital, open_positions=result.open_positions)

    md_arg = strategy_md
    if md_arg is None:
        found = _find_strategy_md(strategy, out)
        if found is not None:
            md_arg = found
            target = out / SAVED_STRATEGY_MD
            if found.resolve() != target.resolve():
                target.write_text(found.read_text(encoding="utf-8"), encoding="utf-8")
    elif isinstance(md_arg, Path):
        if not md_arg.is_file():
            raise FileNotFoundError(f"strategy_md not found: {md_arg}")

    html = build_html(result, strategy, m, out, strategy_md=md_arg, prompt_html_path=prompt_html_path,
                      meta=run_meta)
    html_path = out / REPORT_HTML
    html_path.write_text(html, encoding="utf-8")
    xlsx_path = write_excel(out / REPORT_XLSX, result, strategy, m, _strategy_yaml_text(strategy, out), universe)
    return ReportOutput(html_path, xlsx_path, m)


def build_report_from_run(run_dir: Union[str, Path], universe: Optional[pd.DataFrame] = None) -> ReportOutput:
    """Rebuild the report of a saved run folder (only ``report.html``, ``results.xlsx`` and
    ``strategy.md`` are written there)."""
    run = load_run(run_dir)
    if run.strategy is None:
        raise FileNotFoundError(f"{run.run_dir} has no strategy.yaml: cannot build a report")
    return build_report(run.result, run.strategy, run.run_dir, run_meta=run.meta, universe=universe)
