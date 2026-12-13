"""V1 parity test: the framework must reproduce the original ``N500_Momentum_V1.py`` run.

WHAT IT DOES
    Runs ``tests/fixtures/strategy.yaml`` (V1-equivalent: 6 holdings, rank exit 6, monthly,
    ``same_close`` fills, zero costs, 5% cash) over the V1 window (2021-11-01 .. 2026-11-30,
    capital 1,000,000) on the REAL prices in the local PriceStore, then compares the result with
    the reference outputs of the original script, copied into ``tests/reference/``:

    * ``Closed_Trades``      trade by trade: symbol, entry date, exit date, exit reason
                             (strict), plus qty / entry price / exit price (relative tolerance);
    * ``Monthly_Portfolio``  portfolio value and cash at every rebalance date, and the final value.
    * ``Universe``           (status == "Loaded") gives the exact V1 symbol list.

    It SKIPS (with a message) when the store holds none of the reference symbols, so it is
    harmless offline. Other tests here (comparison logic on hand-made frames, reference-file
    integrity) always run.

HOW TO RUN IT ON THE OTHER SYSTEM (from the ``trading_framework/`` folder)
    1. ``pip install -r requirements.txt``
    2. ``python run.py data update`` (needs the network; downloads about 12 years, so the history
       starts before 2019-02-05, which is 1000 calendar days before the V1 start - the monthly
       RSI is an EWM, so its value depends on how far back the history starts). To use data you
       copied from another machine instead: ``python run.py data import <folder>``.
    3. ``python -m pytest tests/test_v1_parity.py -v -rs``

    The run is only comparable if the stored prices equal the prices V1 downloaded. Differences
    can come from a later download date (late data corrections, symbol changes) and from stocks
    that dropped out of the index. If the test fails, read the printed mismatch list first.

TOLERANCES (environment variables, defaults in brackets)
    ``PARITY_MAX_TRADE_MISMATCH`` [0]    trades allowed to differ in symbol/dates/reason
    ``PARITY_VALUE_RTOL``         [0.001]  relative tolerance on portfolio value / cash / prices / qty
    ``PARITY_MIN_COVERAGE``       [0.98]  share of the reference universe that must be stored
"""

import os
from pathlib import Path

import pandas as pd
import pytest

from core import paths
from core.backtest import run_backtest
from core.data.store import PriceStore
from core.pricedata import load_price_data
from core.strategy import load_strategy

REFERENCE_XLSX = paths.tests_dir() / "reference" / "N500_Momentum_V1_Results.xlsx"
FIXTURE = paths.tests_dir() / "fixtures" / "strategy.yaml"

V1_START = "2021-11-01"
V1_END = "2026-11-30"
V1_INITIAL_CAPITAL = 1_000_000.0
V1_DATA_LOOKBACK_DAYS = 1000  # V1: FETCH_START = START_DATE - 1000 days

MAX_TRADE_MISMATCH = int(os.environ.get("PARITY_MAX_TRADE_MISMATCH", "0"))
VALUE_RTOL = float(os.environ.get("PARITY_VALUE_RTOL", "0.001"))
MIN_COVERAGE = float(os.environ.get("PARITY_MIN_COVERAGE", "0.98"))


# ------------------------------------------------------------------ helpers ---

def _day(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d")


def _close(a: float, b: float, rtol: float) -> bool:
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-12)


def compare_trades(ref: pd.DataFrame, got: pd.DataFrame, rtol: float = VALUE_RTOL):
    """Compare closed trades. Returns ``(mismatches, n_ref, n_got)``; ``mismatches`` is a list of text lines.

    Trades are matched on ``(symbol, entry_date)`` after sorting both sides by
    (exit_date, symbol, entry_date). A trade only in one side is a mismatch. For matched trades the exit
    date and exit reason must be equal; qty, entry price and exit price must agree within ``rtol``.
    """
    r = ref.copy()
    g = got.copy()
    for df in (r, g):
        df["entry_date"] = _day(df["entry_date"])
        df["exit_date"] = _day(df["exit_date"])
    r = r.set_index(["symbol", "entry_date"])
    g = g.set_index(["symbol", "entry_date"])
    out = []
    for key in sorted(set(r.index) | set(g.index), key=lambda k: (k[1], k[0])):
        if key not in g.index:
            out.append(f"{key[0]} entered {key[1]}: in reference only")
            continue
        if key not in r.index:
            out.append(f"{key[0]} entered {key[1]}: in framework run only")
            continue
        a, b = r.loc[key], g.loc[key]
        if a["exit_date"] != b["exit_date"]:
            out.append(f"{key[0]} {key[1]}: exit date {a['exit_date']} (ref) vs {b['exit_date']}")
        if a["exit_reason"] != b["exit_reason"]:
            out.append(f"{key[0]} {key[1]}: exit reason {a['exit_reason']} (ref) vs {b['exit_reason']}")
        for col in ("qty", "entry_price", "exit_price"):
            if not _close(float(a[col]), float(b[col]), rtol):
                out.append(f"{key[0]} {key[1]}: {col} {a[col]} (ref) vs {b[col]}")
    return out, len(r), len(g)


def compare_monthly(ref: pd.DataFrame, snaps: pd.DataFrame, rtol: float = VALUE_RTOL):
    """Compare per-rebalance portfolio value and cash. Returns a list of text lines."""
    r = ref.copy()
    r["date"] = _day(r["rebal_date"])
    g = snaps.copy()
    g["date"] = _day(g["signal_date"])
    r = r.set_index("date")
    g = g.set_index("date")
    out = []
    if list(r.index) != list(g.index):
        out.append(f"rebalance dates differ: {len(r)} reference vs {len(g)} framework")
    for d in r.index.intersection(g.index):
        for rc, gc in (("portfolio_value", "portfolio_value"), ("cash", "cash")):
            if not _close(float(r.at[d, rc]), float(g.at[d, gc]), rtol):
                out.append(f"{d}: {rc} {r.at[d, rc]:,.2f} (ref) vs {g.at[d, gc]:,.2f}")
        if int(r.at[d, "n_held"]) != int(g.at[d, "n_held"]):
            out.append(f"{d}: n_held {r.at[d, 'n_held']} (ref) vs {g.at[d, 'n_held']}")
    return out


# ------------------------------------------- always-run tests (no price data) ---

def _ref_trades(rows):
    return pd.DataFrame(rows, columns=["symbol", "entry_date", "exit_date", "exit_reason", "qty", "entry_price", "exit_price"])


def test_compare_trades_identical_and_tolerant():
    ref = _ref_trades([["AAA", "2021-11-01", "2021-12-01", "SL", 100, 10.0, 8.5]])
    got = _ref_trades([["AAA", pd.Timestamp("2021-11-01"), pd.Timestamp("2021-12-01"), "SL", 100, 10.0 * 1.0001, 8.5]])
    mism, n_ref, n_got = compare_trades(ref, got)
    assert mism == [] and (n_ref, n_got) == (1, 1)


def test_compare_trades_reports_every_kind_of_difference():
    ref = _ref_trades([
        ["AAA", "2021-11-01", "2021-12-01", "SL", 100, 10.0, 8.5],
        ["BBB", "2021-11-01", "2022-01-03", "Rotation", 50, 20.0, 22.0],
        ["CCC", "2021-11-01", "2022-02-01", "Trail", 10, 5.0, 4.0],
    ])
    got = _ref_trades([
        ["AAA", "2021-11-01", "2021-12-01", "Trail", 100, 10.0, 8.5],      # reason differs
        ["BBB", "2021-11-01", "2022-01-04", "Rotation", 50, 20.0, 22.0],   # exit date differs
        ["DDD", "2021-11-01", "2022-02-01", "Trail", 10, 5.0, 4.0],        # CCC missing, DDD extra
    ])
    mism, _, _ = compare_trades(ref, got)
    text = "\n".join(mism)
    assert "AAA 2021-11-01: exit reason SL (ref) vs Trail" in text
    assert "BBB 2021-11-01: exit date" in text
    assert "CCC entered 2021-11-01: in reference only" in text
    assert "DDD entered 2021-11-01: in framework run only" in text
    assert len(mism) == 4


def test_compare_trades_flags_price_difference_beyond_tolerance():
    ref = _ref_trades([["AAA", "2021-11-01", "2021-12-01", "SL", 100, 10.0, 8.5]])
    got = _ref_trades([["AAA", "2021-11-01", "2021-12-01", "SL", 100, 10.0, 8.6]])
    mism, _, _ = compare_trades(ref, got)
    assert len(mism) == 1 and "exit_price" in mism[0]


def test_compare_monthly_detects_value_drift_and_date_mismatch():
    ref = pd.DataFrame({"rebal_date": ["2021-11-01", "2021-12-01"], "portfolio_value": [1_000_000.0, 1_050_000.0],
                        "cash": [1000.0, 2000.0], "n_held": [6, 5]})
    snaps = pd.DataFrame({"signal_date": pd.to_datetime(["2021-11-01", "2021-12-01"]),
                          "portfolio_value": [1_000_000.0, 1_051_000.0], "cash": [1000.0, 2000.0], "n_held": [6, 5]})
    assert compare_monthly(ref, snaps) == []                       # 0.095% < 0.1%
    snaps.loc[1, "portfolio_value"] = 1_100_000.0
    assert any("portfolio_value" in m for m in compare_monthly(ref, snaps))
    assert any("rebalance dates differ" in m for m in compare_monthly(ref, snaps.iloc[:1]))


def test_reference_workbook_is_present_and_has_expected_sheets():
    assert REFERENCE_XLSX.is_file(), f"reference workbook missing: {REFERENCE_XLSX}"
    xl = pd.ExcelFile(REFERENCE_XLSX)
    for sheet in ("Closed_Trades", "Monthly_Portfolio", "Universe"):
        assert sheet in xl.sheet_names
    trades = xl.parse("Closed_Trades")
    for col in ("symbol", "entry_date", "exit_date", "exit_reason", "qty", "entry_price", "exit_price"):
        assert col in trades.columns
    monthly = xl.parse("Monthly_Portfolio")
    for col in ("rebal_date", "portfolio_value", "cash", "n_held"):
        assert col in monthly.columns
    assert len(trades) > 0 and len(monthly) > 0


def test_v1_fixture_matches_v1_settings():
    s = load_strategy(FIXTURE)
    assert s.execution.fill == "same_close"
    assert (s.capital.n_hold, s.cash_rate) == (6, 0.05)
    assert s.regime is None
    assert (s.costs.brokerage_pct, s.costs.stt_pct, s.costs.slippage_pct, s.costs.other_pct) == (0.0, 0.0, 0.0, 0.0)


# ------------------------------------------------------- the real parity test ---

def _reference_universe() -> list:
    uni = pd.read_excel(REFERENCE_XLSX, sheet_name="Universe")
    return [str(s).strip() for s in uni.loc[uni["status"] == "Loaded", "symbol"]]


def test_v1_parity_against_reference_outputs():
    store = PriceStore()
    ref_symbols = _reference_universe()
    stored = set(store.symbols())
    present = [s for s in ref_symbols if s in stored]
    if not present:
        pytest.skip(
            "no price data in the local store (data/ is empty): run 'python run.py data update' "
            "(or 'data import <folder>') first, then 'python -m pytest tests/test_v1_parity.py -v -rs'"
        )
    coverage = len(present) / len(ref_symbols)
    assert coverage >= MIN_COVERAGE, (
        f"only {len(present)}/{len(ref_symbols)} reference symbols are stored "
        f"({coverage:.1%} < {MIN_COVERAGE:.0%}); missing e.g. {sorted(set(ref_symbols) - stored)[:10]}"
    )

    strategy = load_strategy(FIXTURE).with_overrides({
        "start_date": V1_START, "end_date": V1_END, "capital.initial_capital": V1_INITIAL_CAPITAL,
    })
    history_start = (pd.Timestamp(V1_START) - pd.Timedelta(days=V1_DATA_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    first_stored = min(store.read(s).index.min() for s in present[:25])
    data = load_price_data(strategy, store=store, symbols=present, history_start=history_start,
                           end=V1_END, calendar="union")
    result = run_backtest(strategy, data, fill="same_close")

    xl = pd.ExcelFile(REFERENCE_XLSX)
    ref_trades = xl.parse("Closed_Trades")
    ref_monthly = xl.parse("Monthly_Portfolio")

    mism, n_ref, n_got = compare_trades(ref_trades, result.trades)
    monthly_mism = compare_monthly(ref_monthly, result.snapshots)
    final_ref = float(ref_monthly["portfolio_value"].iloc[-1])
    final_got = float(result.snapshots["portfolio_value"].iloc[-1])

    report = [
        f"reference trades: {n_ref}, framework trades: {n_got}, trade mismatches: {len(mism)} "
        f"(allowed {MAX_TRADE_MISMATCH})",
        f"final value (last rebalance): reference {final_ref:,.2f} vs framework {final_got:,.2f}",
        f"history starts {first_stored.date()} (V1 fetched from {history_start}); "
        f"stored symbols covering the reference universe: {len(present)}/{len(ref_symbols)}",
    ]
    report += ["TRADE: " + m for m in mism[:40]]
    report += ["MONTHLY: " + m for m in monthly_mism[:40]]
    message = "\n".join(report)
    print("\n" + message)

    assert len(mism) <= MAX_TRADE_MISMATCH, message
    assert not monthly_mism, message
    assert _close(final_ref, final_got, VALUE_RTOL), message
