"""Report (HTML + Excel), comparison and CLI round trips on small synthetic runs (offline)."""

import copy
import json
import re
import time

import numpy as np
import pandas as pd
import pytest
import yaml

import run as run_cli
from core import report as R
from core.backtest import run_backtest, save_result
from core.compare import compare_runs
from core.report import build_report, build_report_from_run, load_run, render_markdown
from core.strategy import validate_strategy_dict
from tests.synth import BASE, N, bear_index, calendar, make_data, make_strategy, ramp

try:
    import plotly  # noqa: F401
    HAVE_PLOTLY = True
except ImportError:  # pragma: no cover
    HAVE_PLOTLY = False
try:
    import openpyxl  # noqa: F401
    HAVE_OPENPYXL = True
except ImportError:  # pragma: no cover
    HAVE_OPENPYXL = False

needs_plotly = pytest.mark.skipif(not HAVE_PLOTLY, reason="plotly is not installed: HTML report tests skipped "
                                  "(run them on the system that has the requirements installed)")
needs_openpyxl = pytest.mark.skipif(not HAVE_OPENPYXL, reason="openpyxl is not installed: Excel tests skipped")

REGIME = {"block": "regime_filter", "params": {"dma_period": 3}, "exit_all": True, "skip_entries": True}
EVIL = "<script>alert(1)</script>"


def markup_only(html):
    """HTML with the bodies of <script> blocks removed (plotly.js contains URL string literals)."""
    return re.sub(r"<script[^>]*>.*?</script>", "<script></script>", html, flags=re.S | re.I)


def assert_self_contained(html):
    assert not re.search(r"<script[^>]+src\s*=", html, re.I)
    markup = markup_only(html)
    assert not re.search(r"<link\b", markup, re.I)
    assert not re.search(r"<(iframe|embed|object|img|source|video|audio)\b", markup, re.I)
    assert not re.search(r"(src|href|action|poster)\s*=\s*[\"']?\s*(https?:)?//", markup, re.I)
    assert "@import" not in markup and not re.search(r"url\(\s*[\"']?(https?:)?//", markup, re.I)
    assert "cdn.plot.ly" not in markup


def ramps():
    return {"A": ramp(0.05), "B": ramp(0.04), "C": ramp(0.03), "D": ramp(0.02), "E": ramp(0.01), "F": np.full(N, 100.0)}


def make_result(fill="next_open", regime=False, costs=None, meta=None):
    meta = meta if meta is not None else {"A": "Banks", "B": "IT"}
    data = make_data(ramps(), open_factor=0.995, index=bear_index() if regime else np.linspace(100, 130, N), meta=meta)
    kwargs = {"execution": {"fill": fill}}
    if regime:
        kwargs["regime"] = REGIME
    strat = make_strategy(list(ramps()), n_hold=3, rank_exit=3, **kwargs)
    if costs:
        strat = strat.with_overrides({f"costs.{k}": v for k, v in costs.items()})
    return strat, run_backtest(strat, data)


@pytest.fixture
def run_folder(tmp_path):
    strat, res = make_result(regime=True)
    out = save_result(res, strat, tmp_path / "runA", extra_meta={"symbols_loaded": 6, "data_notes": ["a note"]})
    return strat, res, out


# --------------------------------------------------------------- markdown ---

def test_markdown_renders_basics_and_escapes_everything():
    md = ("# Title <b>x</b>\n\nSome **bold** and `code <i>` text.\n\n- one\n- two <script>\n\n1. first\n2. second\n\n"
          "| a | b |\n|---|---|\n| 1 | <img src=x onerror=alert(1)> |\n\n```\nraw <tag>\n```\n\n> quoted\n\n[link](javascript:alert(1))")
    out = render_markdown(md)
    assert "<h3>Title &lt;b&gt;x&lt;/b&gt;</h3>" in out
    assert "<strong>bold</strong>" in out and "<code>code &lt;i&gt;</code>" in out
    assert "<ul><li>one</li><li>two &lt;script&gt;</li></ul>" in out and "<ol><li>first</li>" in out
    assert "<table" in out and "<th>a</th>" in out and "&lt;img src=x onerror=alert(1)&gt;" in out
    assert "<pre>raw &lt;tag&gt;\n</pre>" in out or "<pre>raw &lt;tag&gt;</pre>" in out
    assert "<blockquote>quoted</blockquote>" in out
    for bad in ("<script", "<img", "<b>x", "<a href"):
        assert bad not in out
    assert render_markdown("") == "" and render_markdown(None) == ""


# ------------------------------------------------------------ html report ---

@needs_plotly
def test_report_is_self_contained_with_all_sections_and_kpis(tmp_path):
    strat, res = make_result(regime=True)
    out = build_report(res, strat, tmp_path / "r1")
    html = out.html_path.read_text(encoding="utf-8")
    assert out.html_path.name == "report.html" and out.xlsx_path.name == "results.xlsx"
    assert_self_contained(html)
    assert html.count("plotly.js v") >= 1 and len(html) > 1_000_000     # the bundle is inline
    for title in ("Backtest Report", "Closed Trades History", "Open Positions as of", "Pending trades for the latest signal",
                  "Strategy rules", "Schedule and execution", "Cost assumptions", "Notes and limitations"):
        assert title in html, title
    for chart in ("Portfolio Value Growth", "Daily Drawdown", "Monthly Returns Heatmap", "Annual Returns",
                  "PnL % Distribution", "Exit Reason Breakdown"):
        assert chart in html, chart
    m = out.metrics
    assert f"{m.cagr_pct:.2f}%" in html and f"{m.max_dd_pct:.2f}%" in html and f"{m.sharpe:.2f}" in html
    assert f"₹{m.final_value:,.0f}" in html
    assert f"Closed Trades History ({m.n_trades} trades)" in html
    assert "BEAR Months" in html and "BEAR regime" in html          # regime shading trace + KPI
    assert html.count("rgba(229, 62, 62, 0.20)") >= 1                # the shaded BEAR band


@needs_plotly
def test_report_without_regime_has_no_bear_shading_or_kpi(tmp_path):
    strat, res = make_result(regime=False)
    html = build_report(res, strat, tmp_path / "r2").html_path.read_text(encoding="utf-8")
    assert "BEAR Months" not in html and "BEAR regime" not in html and "no regime filter" in html


@needs_plotly
def test_zero_costs_warning_is_shown_and_disappears_with_costs(tmp_path):
    strat, res = make_result()
    html = build_report(res, strat, tmp_path / "z").html_path.read_text(encoding="utf-8")
    assert "Costs are zero - results are optimistic." in html
    strat2, res2 = make_result(costs={"brokerage_pct": 0.001, "slippage_pct": 0.002})
    html2 = build_report(res2, strat2, tmp_path / "c").html_path.read_text(encoding="utf-8")
    assert "Costs are zero" not in html2
    assert "0.1000% of traded value" in html2 and "0.2000% against you" in html2


@needs_plotly
def test_schedule_execution_and_survivorship_text(tmp_path):
    strat, res = make_result(fill="next_open")
    html = build_report(res, strat, tmp_path / "e1").html_path.read_text(encoding="utf-8")
    assert "Weekly on Friday" in html and "OPEN of the next trading day" in html
    assert "Survivorship bias" in html
    strat2, res2 = make_result(fill="same_close")
    html2 = build_report(res2, strat2, tmp_path / "e2").html_path.read_text(encoding="utf-8")
    assert "SAME close" in html2


@needs_plotly
def test_pending_trades_for_the_latest_signal_are_listed(tmp_path):
    data = make_data(ramps(), open_factor=0.99, meta={"A": "Banks"})
    strat = make_strategy(list(ramps()), n_hold=3, execution={"fill": "next_open"})
    res = run_backtest(strat, data, end=calendar()[4])      # the first Friday signal fills after the window
    assert len(res.pending) > 0
    html = build_report(res, strat, tmp_path / "p").html_path.read_text(encoding="utf-8")
    assert f"Pending trades for the latest signal ({len(res.pending)} actions)" in html
    assert "<th>Action</th>" in html and "BUY" in html


@needs_plotly
def test_injected_script_in_symbol_category_strategy_text_and_warnings_is_escaped(tmp_path):
    d = copy.deepcopy(BASE)
    d["name"] = "synthetic"
    d["description"] = EVIL
    strat, res = make_result(meta={"A": EVIL, "B": "<img src=x onerror=alert(2)>"})
    res.trades.loc[0, "symbol"] = EVIL
    res.open_positions.loc[0, "symbol"] = EVIL
    res.warnings.append(EVIL)
    res.snapshots.loc[0, "regime"] = res.snapshots.loc[0, "regime"]
    md = f"# Rules {EVIL}\n\n- bullet {EVIL}\n\n| a |\n|---|\n| {EVIL} |\n"
    out = build_report(res, strat, tmp_path / "x", strategy_md=md)
    html = out.html_path.read_text(encoding="utf-8")
    assert EVIL not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<img src=x onerror" not in html
    # outside the plotly bundle there must be no unexpected inline script blocks
    assert EVIL not in markup_only(html) and "alert(1)" not in markup_only(html).replace("&lt;script&gt;alert(1)&lt;/script&gt;", "")
    x = pd.ExcelFile(out.xlsx_path)
    ct = x.parse("Closed_Trades")
    assert EVIL in set(ct["symbol"].astype(str))             # stored as text, not interpreted


@needs_plotly
def test_strategy_md_is_found_in_the_strategy_folder_copied_and_survives_a_rebuild(tmp_path):
    sdir = tmp_path / "strategies" / "synthetic"
    sdir.mkdir(parents=True)
    d = copy.deepcopy(BASE)
    d["universe"] = list(ramps())
    d["capital"]["n_hold"] = 3
    d["exits"] = [{"block": "rank_rotation", "params": {"rank_exit": 3}}]
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(d), encoding="utf-8")
    (sdir / "strategy.md").write_text("# Momentum rules\n\n- hold three stocks\n", encoding="utf-8")
    (sdir / "prompt.html").write_text("<html>prompt</html>", encoding="utf-8")
    from core.strategy import load_strategy
    strat = load_strategy(sdir / "strategy.yaml")
    res = run_backtest(strat, make_data(ramps(), open_factor=0.995, index=np.linspace(100, 130, N)))
    run = save_result(res, strat, tmp_path / "runs" / "synthetic_1")
    out = build_report(res, strat, run)
    html = out.html_path.read_text(encoding="utf-8")
    assert "<h3>Momentum rules</h3>" in html and "hold three stocks" in html
    assert (run / "strategy.md").read_text(encoding="utf-8").startswith("# Momentum rules")
    assert "Original prompt" in html and "prompt.html" in html          # relative link
    (sdir / "strategy.md").unlink()                                     # later rebuild uses the copy in the run
    html2 = build_report_from_run(run).html_path.read_text(encoding="utf-8")
    assert "hold three stocks" in html2


@needs_plotly
def test_missing_strategy_md_and_prompt_are_handled(tmp_path):
    strat, res = make_result()
    html = build_report(res, strat, tmp_path / "nomd").html_path.read_text(encoding="utf-8")
    assert "No strategy.md was found" in html and "Original prompt" not in html


@needs_plotly
def test_report_on_an_empty_run_does_not_crash(tmp_path):
    strat = make_strategy(list(ramps()), n_hold=3)
    res = run_backtest(strat, make_data(ramps()), start="2030-01-01")
    assert res.equity_daily.empty
    out = build_report(res, strat, tmp_path / "empty")
    html = out.html_path.read_text(encoding="utf-8")
    assert "No closed trades." in html and "No open positions." in html
    assert out.xlsx_path.is_file()


@needs_plotly
def test_report_with_no_closed_trades_still_builds(tmp_path):
    data = make_data({"F": np.full(N, 100.0)}, index=np.linspace(100, 110, N))
    strat = make_strategy(["F"], n_hold=3)
    res = run_backtest(strat, data)
    assert res.trades.empty
    html = build_report(res, strat, tmp_path / "nt").html_path.read_text(encoding="utf-8")
    assert "Closed Trades History (0 trades)" in html and "No closed trades" in html


# ------------------------------------------------------------------ excel ---

@needs_openpyxl
def test_excel_has_expected_sheets_and_row_counts(tmp_path):
    strat, res = make_result(regime=True)
    if not HAVE_PLOTLY:
        pytest.skip("plotly is not installed: build_report needs it; Excel writer tested via write_excel below")
    out = build_report(res, strat, tmp_path / "xl")
    x = pd.ExcelFile(out.xlsx_path)
    assert x.sheet_names == ["Summary", "Monthly_Portfolio", "Closed_Trades", "Open_Positions", "Pending_Trades",
                             "Daily_Equity", "Strategy", "Universe"]
    assert len(x.parse("Closed_Trades")) == len(res.trades) > 0
    assert len(x.parse("Open_Positions")) == len(res.open_positions)
    assert len(x.parse("Monthly_Portfolio")) == len(res.snapshots)
    assert len(x.parse("Daily_Equity")) == len(res.equity_daily)
    assert len(x.parse("Pending_Trades")) == len(res.pending)
    assert len(x.parse("Universe")) == len(strat.universe)
    summ = x.parse("Summary").set_index("Metric")["Value"]
    assert float(summ["CAGR%"]) == pytest.approx(out.metrics.cagr_pct, abs=0.01)
    assert summ["Strategy"] == "synthetic"
    assert "Costs_Note" in summ.index and "Bear_Months" in summ.index
    yaml_lines = x.parse("Strategy")["strategy.yaml"].astype(str).tolist()
    assert any(line.startswith("name:") for line in yaml_lines)
    mp = x.parse("Monthly_Portfolio")
    assert "BEAR" in set(mp["regime"].astype(str))
    # trades colour coded green/red like V1
    from openpyxl import load_workbook
    ws = load_workbook(out.xlsx_path)["Closed_Trades"]
    assert ws.cell(row=2, column=1).fill.start_color.rgb.endswith("D4EDDA")


@needs_openpyxl
def test_excel_writer_keeps_formula_looking_text_as_text_and_works_without_plotly(tmp_path):
    from core.metrics import metrics_for_result
    strat, res = make_result()
    res.trades.loc[0, "symbol"] = "=1+1"
    path = R.write_excel(tmp_path / "t.xlsx", res, strat, metrics_for_result(res), "name: x\n")
    from openpyxl import load_workbook
    ws = load_workbook(path)["Closed_Trades"]
    sym_col = [c.value for c in ws[1]].index("symbol") + 1
    cells = [ws.cell(row=r, column=sym_col) for r in range(2, ws.max_row + 1)]
    assert any(c.value == "=1+1" and c.data_type != "f" for c in cells)


# -------------------------------------------------------- load / round trip ---

def test_load_run_rebuilds_tables_strategy_and_meta(run_folder):
    strat, res, out = run_folder
    run = load_run(out)
    assert run.strategy.name == "synthetic" and run.meta["symbols_loaded"] == 6
    assert run.result.initial_capital == res.initial_capital and run.result.fill_mode == res.fill_mode
    assert len(run.result.trades) == len(res.trades) and len(run.result.snapshots) == len(res.snapshots)
    assert pd.api.types.is_datetime64_any_dtype(run.result.equity_daily["date"])
    assert pd.api.types.is_datetime64_any_dtype(run.result.snapshots["signal_date"])
    assert run.result.warnings == res.warnings
    from core.metrics import metrics_for_result
    a, b = metrics_for_result(run.result), metrics_for_result(res)
    assert a.cagr_pct == pytest.approx(b.cagr_pct) and a.n_trades == b.n_trades
    assert a.bear_months == b.bear_months and a.max_dd_pct == pytest.approx(b.max_dd_pct)


def test_load_run_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path / "missing")
    (tmp_path / "plain").mkdir()
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path / "plain")


@needs_plotly
def test_build_report_from_run_is_read_only_apart_from_report_files(run_folder):
    strat, res, out = run_folder
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    rep = build_report_from_run(out)
    assert rep.html_path.parent == out.resolve() or rep.html_path.parent == out
    after = {p.name for p in out.iterdir()}
    assert after - set(before) <= {"report.html", "results.xlsx", "strategy.md"}
    for name, data in before.items():
        assert (out / name).read_bytes() == data, name
    assert "a note" in rep.html_path.read_text(encoding="utf-8")        # data_notes from run_meta.json


# ---------------------------------------------------------------- compare ---

@needs_plotly
def test_compare_two_saved_runs(tmp_path):
    s1, r1 = make_result(fill="next_open", regime=True)
    s2, r2 = make_result(fill="same_close", regime=True, costs={"brokerage_pct": 0.002})
    d1 = save_result(r1, s1, tmp_path / "runs" / "a_1")
    d2 = save_result(r2, s2.with_overrides({"name": "synthetic_costs"}), tmp_path / "runs" / "b_1")
    before = {p: p.read_bytes() for d in (d1, d2) for p in d.iterdir()}
    out = compare_runs([d1, d2], tmp_path / "cmp")
    html = out.html_path.read_text(encoding="utf-8")
    assert out.html_path.name == "comparison.html" and out.xlsx_path.name == "comparison.xlsx"
    assert_self_contained(html)
    assert "Equity curves" in html and "Daily drawdown" in html and "Metrics side by side" in html
    assert "synthetic_costs" in html and "Benchmark" in html
    for label in ("CAGR %", "Max drawdown %", "Sharpe", "Sortino", "Calmar", "Trades", "Trade win rate %",
                  "Costs paid", "Turnover % / year"):
        assert label in html and label in out.table.index
    assert list(out.table.columns) == out.labels == ["synthetic", "synthetic_costs"]
    from core.metrics import metrics_for_result
    m1 = metrics_for_result(load_run(d1).result)
    assert out.table.loc["CAGR %", "synthetic"] == pytest.approx(m1.cagr_pct)
    assert out.table.loc["Costs paid", "synthetic_costs"] > 0
    assert out.table.loc["Costs paid", "synthetic"] == 0
    assert "different fill models" in html
    assert {p: p.read_bytes() for d in (d1, d2) for p in d.iterdir()} == before      # inputs untouched
    if HAVE_OPENPYXL:
        x = pd.ExcelFile(out.xlsx_path)
        assert x.sheet_names == ["Metrics", "Equity_Normalised"]
        assert len(x.parse("Metrics")) == len(out.table)
        eqn = x.parse("Equity_Normalised")
        assert eqn.iloc[0]["synthetic"] == pytest.approx(100.0 * r1.equity_daily["portfolio_value"].iloc[0]
                                                         / r1.equity_daily["portfolio_value"].iloc[0])


@needs_plotly
def test_compare_same_strategy_twice_disambiguates_labels_and_escapes(tmp_path):
    s, r = make_result()
    d1 = save_result(r, s, tmp_path / "x_1")
    d2 = save_result(r, s, tmp_path / "x_2")
    out = compare_runs([d1, d2], tmp_path / "cmp2")
    assert out.labels == ["synthetic (x_1)", "synthetic (x_2)"]
    same = compare_runs([d1, d1], tmp_path / "cmp_same")        # the same folder twice must not break the xlsx
    assert same.labels == ["synthetic (x_1) #1", "synthetic (x_1) #2"]
    with pytest.raises(ValueError):
        compare_runs([], tmp_path / "none")
    with pytest.raises(FileNotFoundError):
        compare_runs([d1, tmp_path / "nope"], tmp_path / "cmp3")


@needs_plotly
def test_compare_default_output_goes_under_runs_dir(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr("core.compare.paths.runs_dir", lambda: runs)
    s, r = make_result()
    d1 = save_result(r, s, runs / "a_1")
    out = compare_runs([d1])
    assert out.html_path.parent.parent == runs and out.html_path.parent.name.startswith("compare_")


# -------------------------------------------------------------------- CLI ---

def _cli_store(tmp_path):
    from core.data.store import PriceStore
    store = PriceStore(tmp_path / "store")
    idx = pd.bdate_range("2024-01-01", periods=N)
    for sym, path in {**ramps(), "IDX": np.linspace(100, 130, N)}.items():
        close = pd.Series(path, index=idx)
        store.write(sym, pd.DataFrame({"open": close * 0.99, "high": close, "low": close * 0.98,
                                       "close": close, "volume": 1000.0}), source="test")


def _cli_yaml(path):
    d = copy.deepcopy(BASE)
    d["universe"] = list(ramps())
    d["capital"]["n_hold"] = 3
    d["exits"] = [{"block": "hard_stop", "params": {"sl_pct": 0.15}},
                  {"block": "rank_rotation", "params": {"rank_exit": 3}}]
    path.write_text(yaml.safe_dump(d), encoding="utf-8")
    return path


@needs_plotly
def test_cli_backtest_builds_report_then_report_and_compare_round_trip(tmp_path, capsys, monkeypatch):
    _cli_store(tmp_path)
    runs = tmp_path / "runs"
    monkeypatch.setattr(run_cli.paths, "runs_dir", lambda: runs)
    monkeypatch.setattr("core.report.paths.runs_dir", lambda: runs)
    monkeypatch.setattr("core.compare.paths.runs_dir", lambda: runs)
    yml = _cli_yaml(tmp_path / "strategy.yaml")
    opened = []
    monkeypatch.setattr(run_cli, "_open_in_browser", lambda p: opened.append(p))

    rc = run_cli.main(["backtest", str(yml), "--data-dir", str(tmp_path / "store"), "--fill", "next_open"])
    out = capsys.readouterr().out
    assert rc == 0, out
    folder = next(runs.iterdir())
    assert (folder / "report.html").is_file() and (folder / "results.xlsx").is_file()
    assert "report.html" in out and "results.xlsx" in out and not opened     # no auto-open

    first = (folder / "report.html").read_text(encoding="utf-8")
    (folder / "report.html").unlink()
    (folder / "results.xlsx").unlink()
    rc = run_cli.main(["report", folder.name, "--open"])                     # by name under runs/
    out = capsys.readouterr().out
    assert rc == 0 and (folder / "report.html").is_file() and (folder / "results.xlsx").is_file()
    assert len(opened) == 1 and opened[0].name == "report.html"
    again = (folder / "report.html").read_text(encoding="utf-8")
    assert "Backtest Report" in again and "Pending trades" in again
    m_first = re.search(r"CAGR</div><div class=\"kpi-value kpi-highlight\">([^<]+)<", first).group(1)
    m_again = re.search(r"CAGR</div><div class=\"kpi-value kpi-highlight\">([^<]+)<", again).group(1)
    assert m_first == m_again

    time.sleep(1.1)                                    # run folders are named by wall-clock seconds
    rc = run_cli.main(["backtest", str(yml), "--data-dir", str(tmp_path / "store"), "--fill", "same_close"])
    assert rc == 0
    capsys.readouterr()
    folders = sorted(runs.iterdir())
    assert len(folders) == 2
    rc = run_cli.main(["compare", folders[0].name, str(folders[1]), "--out", str(tmp_path / "cmp"), "--open"])
    out = capsys.readouterr().out
    assert rc == 0 and (tmp_path / "cmp" / "comparison.html").is_file() and (tmp_path / "cmp" / "comparison.xlsx").is_file()
    assert "comparison.html" in out and len(opened) == 2


def test_cli_report_and_compare_errors_exit_nonzero(tmp_path, capsys):
    assert run_cli.main(["report", str(tmp_path / "missing")]) == 1
    assert "Error" in capsys.readouterr().out
    assert run_cli.main(["compare", str(tmp_path / "missing")]) == 1
    assert "Error" in capsys.readouterr().out



def test_report_module_import_does_not_require_plotly_at_import_time():
    src = open(R.__file__, encoding="utf-8").read()
    top = src.split("def _title")[0]
    assert not re.search(r"^import plotly|^from plotly", top, re.M)
