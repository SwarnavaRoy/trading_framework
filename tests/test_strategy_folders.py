"""Strategy folders: structure, loading, differences between versions and an offline end-to-end smoke run.

Everything runs offline in tmp dirs on synthetic prices (no data files, no network).
"""

import re

import numpy as np
import pandas as pd
import pytest
import yaml

import run as run_cli
from core import paths
from core.backtest import run_backtest, save_result
from core.report import build_report, render_markdown
from core.strategy import ALLOWED_TOP_KEYS, list_strategies, load_strategy
from tests.synth import calendar, make_data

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

needs_plotly = pytest.mark.skipif(not HAVE_PLOTLY, reason="plotly is not installed: report tests skipped")

REAL = [
    "etf_momentum",
    "n500_momentum_v1_base",
    "n500_momentum_v2_wider",
    "n500_momentum_v3_biweekly",
    "n500_momentum_v3_regime",
    "n500_momentum_v3_weekly",
]
V3_NAME = "n500_momentum_v3_regime"
REQUIRED_HEADINGS = [
    "Idea",
    "Universe",
    "When it trades",
    "Entry rules",
    "Exit rules",
    "Position sizing",
    "Regime filter",
    "Costs & assumptions",
    "Known risks/limitations",
    "Known differences from the original script",
    "Changelog",
    "How to run",
]


def folder(name):
    return paths.strategy_dir(name)


def flatten(obj, prefix=""):
    """Flatten nested dicts/lists to ``{path: leaf}``."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def differing_paths(a, b):
    fa, fb = flatten(a.to_dict()), flatten(b.to_dict())
    return {k for k in set(fa) | set(fb) if fa.get(k, "<missing>") != fb.get(k, "<missing>")}


def headings(md_text):
    return [m.group(1).strip() for m in re.finditer(r"^##\s+(.*)$", md_text, flags=re.M)]


# ------------------------------------------------------------ structure ---

@pytest.mark.parametrize("name", REAL)
def test_real_folder_has_all_files_and_validates(name):
    d = folder(name)
    for fname in ("strategy.yaml", "strategy.md", "prompt.html"):
        f = d / fname
        assert f.is_file() and f.stat().st_size > 0, f"{name}/{fname} missing or empty"
    assert "<html" in (d / "prompt.html").read_text(encoding="utf-8").lower()
    strat = load_strategy(name)
    assert strat.name == name
    c = strat.costs
    assert c.brokerage_pct == c.stt_pct == c.slippage_pct == c.other_pct == 0.0
    assert strat.execution.fill == "next_open"


@pytest.mark.parametrize("name", REAL + ["_template"])
def test_yaml_lists_all_cost_keys_with_comments(name):
    text = (folder(name) / "strategy.yaml").read_text(encoding="utf-8")
    for key in ("brokerage_pct", "stt_pct", "slippage_pct", "other_pct"):
        assert re.search(rf"^\s+{key}:\s*0(\.0)?\s*(#.*)?$", text, flags=re.M), key
    assert re.search(r"^#.*[Cc]osts", text, flags=re.M)


@pytest.mark.parametrize("name", REAL + ["_template"])
def test_markdown_has_required_headings_and_renders(name):
    text = (folder(name) / "strategy.md").read_text(encoding="utf-8")
    found = headings(text)
    for h in REQUIRED_HEADINGS:
        assert any(x == h or x.startswith(h) for x in found), f"{name}: missing section '{h}' (found {found})"
    html = render_markdown(text)
    assert "<h3>" in html and "<script" not in html
    assert len(text.splitlines()) <= 125, f"{name}/strategy.md is too long"


@pytest.mark.parametrize("name", REAL)
def test_markdown_states_fill_difference_and_survivorship(name):
    text = (folder(name) / "strategy.md").read_text(encoding="utf-8").lower()
    assert "next open" in text or "next_open" in text
    assert "same close" in text or "same-close" in text
    assert "survivorship" in text
    assert "zero" in text


@pytest.mark.parametrize("name", ["n500_momentum_v3_weekly", "n500_momentum_v3_biweekly"])
def test_examples_are_marked_not_validated(name):
    assert "not validated" in (folder(name) / "strategy.md").read_text(encoding="utf-8").lower()
    assert "not validated" in (folder(name) / "strategy.yaml").read_text(encoding="utf-8").lower()


def test_etf_markdown_lists_the_substitution_gap():
    text = (folder("etf_momentum") / "strategy.md").read_text(encoding="utf-8").lower()
    assert "substitution" in text and "gap" in text
    assert "thin" in text


def test_no_absolute_paths_in_created_files():
    roots = [paths.strategies_dir(), paths.root_dir() / "docs"]
    bad = []
    for root in roots:
        for f in root.rglob("*"):
            if f.is_file() and f.suffix in (".yaml", ".md"):
                t = f.read_text(encoding="utf-8")
                if re.search(r"/Users/|/home/|[A-Za-z]:\\", t):
                    bad.append(f.name)
    assert not bad, bad


# ------------------------------------------------------------- listing ---

def test_list_strategies_returns_the_six_and_excludes_template():
    assert list_strategies() == REAL
    assert (folder("_template") / "strategy.yaml").is_file()
    assert "_template" not in list_strategies()


def test_list_strategies_skips_underscore_and_dot_folders(tmp_path):
    for n in ("good", "_hidden", ".dot"):
        (tmp_path / n).mkdir()
        (tmp_path / n / "strategy.yaml").write_text("name: x\n", encoding="utf-8")
    assert list_strategies(base=tmp_path) == ["good"]


def test_cli_strategy_list_and_blocks(capsys):
    assert run_cli.main(["strategy", "list"]) == 0
    out = capsys.readouterr().out
    for n in REAL:
        assert n in out
    assert "_template" not in out
    assert run_cli.main(["blocks"]) == 0
    out = capsys.readouterr().out
    for b in ("momentum_score", "dma_gate", "near_high_gate", "monthly_rsi_gate", "regime_filter",
              "hard_stop", "trailing_stop", "regime_exit", "rank_rotation"):
        assert b in out


@pytest.mark.parametrize("name", REAL)
def test_cli_strategy_validate(name, capsys):
    assert run_cli.main(["strategy", "validate", name]) == 0
    assert "is valid" in capsys.readouterr().out


# ----------------------------------------------------------- differences ---

def test_v1_v2_v3_differ_only_in_expected_keys():
    v1, v2, v3 = (load_strategy(n) for n in ("n500_momentum_v1_base", "n500_momentum_v2_wider", V3_NAME))
    assert differing_paths(v1, v2) == {
        "name", "description", "capital.n_hold", "exits[2].params.rank_exit"}
    assert differing_paths(v2, v3) == {
        "name", "description", "regime", "regime.block", "regime.params.index_symbol",
        "regime.params.dma_period", "regime.params.default_bull", "regime.exit_all", "regime.skip_entries"}
    assert (v1.capital.n_hold, v2.capital.n_hold, v3.capital.n_hold) == (6, 15, 15)

    def rank(s):
        return next(e.params["rank_exit"] for e in s.exits if e.name == "rank_rotation")

    assert (rank(v1), rank(v2), rank(v3)) == (6, 30, 30)
    assert v1.regime is None and v2.regime is None
    assert v3.regime.block == "regime_filter" and v3.regime.params["dma_period"] == 200
    assert v3.regime.exit_all and v3.regime.skip_entries
    for s in (v1, v2, v3):
        assert s.universe == "nifty500" and s.schedule.frequency == "monthly"
        assert s.capital.initial_capital == 1_000_000
        assert s.score.params["lookbacks"] == [21, 63, 126, 252]
        assert s.score.params["weights"] == [0.15, 0.40, 0.30, 0.15]
        assert [f.name for f in s.entry_filters] == ["near_high_gate", "monthly_rsi_gate", "dma_gate"]
        assert [e.name for e in s.exits] == ["hard_stop", "trailing_stop", "rank_rotation"]
        assert s.cash_rate == 0.05
        assert (s.start_date, s.end_date) == ("2021-11-01", "2026-11-30")


@pytest.mark.parametrize("name,freq", [("n500_momentum_v3_weekly", "weekly"), ("n500_momentum_v3_biweekly", "biweekly")])
def test_weekly_and_biweekly_differ_from_v3_only_in_schedule(name, freq):
    v3, other = load_strategy(V3_NAME), load_strategy(name)
    diff = differing_paths(v3, other)
    assert {"name", "description", "schedule.frequency"} <= diff
    assert all(k in {"name", "description"} or k.startswith("schedule.") for k in diff), diff
    assert other.schedule.frequency == freq and other.schedule.weekday == 4


def test_etf_strategy_matches_the_original_script_constants():
    s = load_strategy("etf_momentum")
    assert s.universe == "etf" and s.schedule.frequency == "monthly"
    assert s.capital.n_hold == 6 and s.capital.initial_capital == 1_000_000
    assert [f.name for f in s.entry_filters] == ["dma_gate"] and s.entry_filters[0].params["period"] == 200
    assert s.regime is None
    assert [(e.name, e.params) for e in s.exits] == [
        ("hard_stop", {"sl_pct": 0.15}), ("trailing_stop", {"trail_pct": 0.20}), ("rank_rotation", {"rank_exit": 6})]
    assert s.score.params["lookbacks"] == [21, 63, 126, 252] and s.score.params["min_history"] == 262
    assert (s.start_date, s.end_date) == ("2021-01-01", "2026-08-31")


# -------------------------------------------------------------- template ---

def test_template_yaml_is_valid_as_is_and_heavily_commented():
    t = load_strategy(folder("_template") / "strategy.yaml")
    assert t.name == "my_new_strategy" and t.costs.brokerage_pct == 0.0
    text = (folder("_template") / "strategy.yaml").read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    assert set(raw) <= ALLOWED_TOP_KEYS
    assert len([ln for ln in text.splitlines() if ln.lstrip().startswith("#")]) >= 40
    for k in ("weekday", "anchor", "same_close", "near_high_gate", "monthly_rsi_gate", "regime_filter"):
        assert k in text


def test_template_files_and_guide():
    assert not (folder("_template") / "prompt.html").exists()      # optional for new ideas
    guide = (folder("_template") / "README_HOW_TO.md").read_text(encoding="utf-8")
    for needle in ("How to add a new strategy", "strategy validate", "backtest", "report", "compare", "suggest",
                   "record", "go-live", "planned", "Sweeps stable", "Paper-trade", "Start small", "quarterly"):
        assert needle.lower() in guide.lower(), needle
    assert run_cli.blocks_text() in guide            # the block list in the guide is the live `run.py blocks` output
    assert not re.search(r"/Users/|/home/", guide)
    render_markdown(guide)


def test_format_doc_mentions_every_top_level_key_and_block():
    doc = (paths.root_dir() / "docs" / "STRATEGY_FORMAT.md").read_text(encoding="utf-8")
    for k in ALLOWED_TOP_KEYS:
        assert f"`{k}`" in doc, k
    from core import blocks
    for d in blocks.describe():
        assert f"`{d['name']}`" in doc, d["name"]
    for k in ("frequency", "weekday", "anchor", "signal_on", "fill", "initial_capital", "n_hold", "sizing",
              "exit_all", "skip_entries", "brokerage_pct", "stt_pct", "slippage_pct", "other_pct"):
        assert f"`{k}`" in doc, k


# ----------------------------------------------- synthetic end-to-end smoke ---

NBARS = 560
SYMS = [f"S{i:02d}" for i in range(24)]


def synthetic_data():
    """Random-walk panel (mostly up-trending) plus a market index that dips in the middle (a BEAR spell)."""
    rng = np.random.default_rng(7)
    cal = calendar(NBARS)
    drift = np.linspace(0.0012, -0.0002, len(SYMS))
    paths_ = {}
    for sym, mu in zip(SYMS, drift):
        paths_[sym] = 100.0 * np.exp(np.cumsum(rng.normal(mu, 0.012, NBARS)))
    t = np.arange(NBARS)
    index = 1000.0 * np.exp(0.0006 * t - 0.0016 * np.clip(t - 330, 0, 90) + 0.0016 * np.clip(t - 420, 0, 140)
                            + np.cumsum(rng.normal(0, 0.004, NBARS)))
    data = make_data(paths_, n=NBARS, open_factor=0.998, index=index, meta={s: "Cat" for s in SYMS})
    return data, cal


@pytest.fixture(scope="module")
def smoke_runs(tmp_path_factory):
    data, cal = synthetic_data()
    start, end = str(cal[300].date()), str(cal[-1].date())
    out = {}
    root = tmp_path_factory.mktemp("smoke")
    for name in REAL:
        strat = load_strategy(name).with_overrides(
            {"universe": SYMS, "start_date": start, "end_date": end, "benchmark": "IDX"})
        result = run_backtest(strat, data, start=start, end=end)
        out[name] = (strat, result, save_result(result, strat, root / f"{name}_run"))
    return out, root


@pytest.mark.parametrize("name", REAL)
def test_smoke_backtest_runs_on_synthetic_data(name, smoke_runs):
    runs, _ = smoke_runs
    strat, result, folder_ = runs[name]
    assert len(result.snapshots) > 0 and result.final_value > 0
    assert (folder_ / "run_meta.json").is_file() and (folder_ / "strategy.yaml").is_file()
    expected = {"monthly": 5, "biweekly": 15, "weekly": 30}[strat.schedule.frequency]
    assert len(result.snapshots) >= expected, (name, len(result.snapshots))
    assert result.fill_mode == "next_open"
    assert len(result.equity_daily) > 0


def test_smoke_schedule_frequency_orders_the_number_of_rebalances(smoke_runs):
    runs, _ = smoke_runs
    n = {k: len(v[1].snapshots) for k, v in runs.items()}
    assert n["n500_momentum_v3_weekly"] > n["n500_momentum_v3_biweekly"] > n[V3_NAME]


def test_smoke_signal_days_follow_the_schedule(smoke_runs):
    runs, _ = smoke_runs
    weekly = pd.to_datetime(runs["n500_momentum_v3_weekly"][1].snapshots["signal_date"])
    assert set(weekly.dt.weekday) == {4}                       # the synthetic calendar has no holidays
    bi = pd.to_datetime(runs["n500_momentum_v3_biweekly"][1].snapshots["signal_date"])
    assert set(bi.dt.weekday) == {4}
    assert set((bi.diff().dropna().dt.days).tolist()) == {14}
    monthly = pd.to_datetime(runs[V3_NAME][1].snapshots["signal_date"])
    assert monthly.dt.to_period("M").is_unique


def test_smoke_regime_is_recorded_only_for_the_regime_strategies(smoke_runs):
    runs, _ = smoke_runs
    assert runs[V3_NAME][1].snapshots["regime"].isin(["BULL", "BEAR"]).all()
    assert not runs["n500_momentum_v2_wider"][1].snapshots["regime"].isin(["BULL", "BEAR"]).any()


@needs_plotly
@pytest.mark.parametrize("name", REAL)
def test_smoke_report_builds_with_strategy_text(name, smoke_runs):
    runs, root = smoke_runs
    strat, result, _ = runs[name]
    out = build_report(result, strat, root / f"{name}_report", strategy_md=folder(name) / "strategy.md",
                       prompt_html_path=folder(name) / "prompt.html")
    html = out.html_path.read_text(encoding="utf-8")
    assert out.xlsx_path.is_file() or not HAVE_OPENPYXL
    assert "Costs are zero" in html
    assert "Known differences from the original script" in html
    # the link to the original prompt is RELATIVE (never an absolute path), whatever folder the run is in
    hrefs = re.findall(r'href="([^"]*prompt\.html)"', html)
    assert hrefs and all(not h.startswith(("/", "file:", "http")) and f"strategies/{name}/prompt.html" in h
                         for h in hrefs), hrefs


@needs_plotly
def test_smoke_compare_two_runs_through_the_cli(smoke_runs, capsys, tmp_path):
    runs, _ = smoke_runs
    d1, d2 = runs["n500_momentum_v1_base"][2], runs["n500_momentum_v2_wider"][2]
    rc = run_cli.main(["compare", str(d1), str(d2), "--out", str(tmp_path / "cmp")])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert (tmp_path / "cmp" / "comparison.html").is_file()
    assert "n500_momentum_v1_base" in out and "n500_momentum_v2_wider" in out
