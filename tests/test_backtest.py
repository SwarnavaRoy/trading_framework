"""Backtest tests on small synthetic panels (see ``tests/synth.py``), expected values worked out by hand."""

import copy
import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

import run as run_cli
from core import engine
from core.backtest import BacktestError, run_backtest, save_result
from core.data.store import PriceStore
from core.pricedata import PriceFrames
from tests.synth import BASE, FRIDAYS, N, bear_index, calendar, make_data, make_strategy, ramp

CAL = calendar()
REGIME = {"block": "regime_filter", "params": {"dma_period": 3}, "exit_all": True, "skip_entries": True}


def ramps():
    return {"A": ramp(0.05), "B": ramp(0.04), "C": ramp(0.03), "D": ramp(0.02), "E": ramp(0.01), "F": np.full(N, 100.0)}


def with_costs(strat, **costs):
    return strat.with_overrides({f"costs.{k}": v for k, v in costs.items()})


def crash(g, at, factor):
    """100 * (1+g)**t up to ``at``, then flat at ``factor`` times that level."""
    p = ramp(g)
    p[at + 1:] = p[at] * factor
    return p


# ------------------------------------------------------------- basic fills ---

def test_same_close_entries_use_signal_close_and_equal_weight_sizing():
    data = make_data(ramps())
    res = run_backtest(make_strategy(list(ramps()), n_hold=3), data)
    snap = res.snapshots.iloc[0]
    assert snap["signal_date"] == CAL[4] and snap["fill_date"] == CAL[4]
    assert snap["entries"] == "A, B, C" and snap["n_held"] == 3
    pos = res.open_positions.set_index("symbol")
    alloc = 1_000_000 / 3
    spent = 0.0
    for sym in "ABC":
        px = float(data.closes.at[CAL[4], sym])
        qty = math.floor(alloc / px)
        assert pos.at[sym, "qty"] == qty
        assert pos.at[sym, "entry_price"] == pytest.approx(px)
        assert pos.at[sym, "entry_date"] == CAL[4]
        spent += qty * px
    assert snap["cash"] == pytest.approx(1_000_000 - spent)
    assert snap["portfolio_value"] == pytest.approx(1_000_000)
    assert res.pending.empty and res.warnings == []


def test_next_open_fills_at_the_open_of_the_next_trading_day():
    data = make_data(ramps(), open_factor=0.99)
    strat = make_strategy(list(ramps()), n_hold=3, execution={"fill": "next_open"})
    res = run_backtest(strat, data)
    snap = res.snapshots.iloc[0]
    assert snap["signal_date"] == CAL[4] and snap["fill_date"] == CAL[5]
    pos = res.open_positions.set_index("symbol")
    alloc = 1_000_000 / 3
    for sym in "ABC":
        open_px = float(data.opens.at[CAL[5], sym])
        assert open_px == pytest.approx(0.99 * float(data.closes.at[CAL[5], sym]))
        assert pos.at[sym, "entry_price"] == pytest.approx(open_px)        # NOT the signal close
        assert pos.at[sym, "entry_date"] == CAL[5]
        assert pos.at[sym, "qty"] == math.floor(alloc / open_px)


def test_fill_argument_overrides_the_strategy_setting():
    data = make_data(ramps(), open_factor=0.99)
    strat = make_strategy(list(ramps()), n_hold=3, execution={"fill": "next_open"})
    res = run_backtest(strat, data, fill="same_close")
    assert res.fill_mode == "same_close" and res.snapshots.iloc[0]["fill_date"] == CAL[4]
    with pytest.raises(ValueError, match="fill"):
        run_backtest(strat, data, fill="whenever")


def test_missing_open_falls_back_to_the_close_and_is_flagged():
    data = make_data(ramps(), open_factor=0.99)
    data.opens.loc[CAL[5], "B"] = np.nan
    strat = make_strategy(list(ramps()), n_hold=3, execution={"fill": "next_open"})
    res = run_backtest(strat, data)
    pos = res.open_positions.set_index("symbol")
    assert pos.at["B", "entry_price"] == pytest.approx(float(data.closes.at[CAL[5], "B"]))
    assert pos.at["A", "entry_price"] == pytest.approx(float(data.opens.at[CAL[5], "A"]))
    # run to a SELL so the trade log carries the entry note
    paths = ramps()
    paths["B"] = crash(0.04, 9, 0.5)
    data2 = make_data(paths, open_factor=0.99)
    data2.opens.loc[CAL[5], "B"] = np.nan
    res2 = run_backtest(strat, data2)
    row = res2.trades.set_index("symbol").loc["B"]
    assert "open_missing_used_close" in row["fill_note"]


# --------------------------------------------------------------- exits ---

def test_hard_stop_sells_with_reason_SL():
    paths = {"H": crash(0.06, 9, 0.6), "A": ramp(0.01)}
    data = make_data(paths)
    res = run_backtest(make_strategy(["H", "A"], n_hold=2, rank_exit=2), data)
    t = res.trades.set_index("symbol").loc["H"]
    entry = float(data.closes.at[CAL[4], "H"])
    assert t["exit_reason"] == "SL"
    assert t["entry_date"] == CAL[4] and t["exit_date"] == CAL[14]
    assert t["entry_price"] == pytest.approx(entry) and t["exit_price"] == pytest.approx(float(data.closes.at[CAL[14], "H"]))
    assert t["exit_price"] < entry * 0.85
    assert t["peak_price"] == pytest.approx(float(data.closes.at[CAL[9], "H"]))
    assert t["hold_days"] == (CAL[14] - CAL[4]).days
    assert t["pnl_inr"] == pytest.approx(t["proceeds"] - t["cost"]) and t["pnl_pct"] == pytest.approx((t["exit_price"] / entry - 1) * 100)
    assert t["costs_paid"] == 0.0 and t["category"] == "Unknown"


def test_trailing_stop_after_a_peak_sells_with_reason_Trail():
    paths = {"H": crash(0.06, 9, 0.75), "A": ramp(0.01)}
    data = make_data(paths)
    res = run_backtest(make_strategy(["H", "A"], n_hold=2, rank_exit=2), data)
    t = res.trades.set_index("symbol").loc["H"]
    entry, peak = float(data.closes.at[CAL[4], "H"]), float(data.closes.at[CAL[9], "H"])
    px = float(data.closes.at[CAL[14], "H"])
    assert px > entry * 0.85 and px < peak * 0.80          # above the hard stop, below the trail
    assert t["exit_reason"] == "Trail" and t["exit_date"] == CAL[14]


def test_rotation_exit_and_replacement_entry_use_post_sale_cash():
    paths = {"A": crash(0.05, 9, 1.0), "B": ramp(0.02), "C": ramp(0.01)}   # A goes flat after t=9
    data = make_data(paths)
    res = run_backtest(make_strategy(list(paths), n_hold=2, rank_exit=2), data)
    t = res.trades.set_index("symbol").loc["A"]
    assert t["exit_reason"] == "Rotation" and t["exit_date"] == CAL[14]
    snap = res.snapshots.set_index("signal_date").loc[CAL[14]]
    assert snap["exits"] == "A" and snap["entries"] == "C" and snap["n_held"] == 2
    # sizing base = (kept B value + cash incl. A's sale) / n_hold, fixed before the entry (V1 line 443)
    before = res.snapshots.set_index("signal_date").loc[CAL[9]]
    pos = res.open_positions.set_index("symbol")
    b_val = pos.at["B", "qty"] * float(data.closes.at[CAL[14], "B"])
    cash_after_sale = before["cash"] + t["proceeds"]
    c_px = float(data.closes.at[CAL[14], "C"])
    alloc = (b_val + cash_after_sale) / 2
    assert pos.at["C", "qty"] == math.floor(alloc / c_px) and pos.at["C", "entry_date"] == CAL[14]
    assert snap["cash"] == pytest.approx(cash_after_sale - pos.at["C", "qty"] * c_px)


def test_entry_is_skipped_when_the_allocation_exceeds_available_cash_like_v1():
    # B has outgrown A, so (kept B + cash) / 2 is more than the cash left after selling A: V1 skips C
    paths = {"A": crash(0.05, 9, 1.0), "B": ramp(0.04), "C": ramp(0.03)}
    data = make_data(paths)
    res = run_backtest(make_strategy(list(paths), n_hold=2, rank_exit=2), data)
    snap = res.snapshots.set_index("signal_date").loc[CAL[14]]
    assert snap["exits"] == "A" and snap["entries"] == "" and snap["n_held"] == 1


# -------------------------------------------------------------- regime ---

def test_bear_regime_exits_all_skips_entries_then_reenters_in_bull():
    data = make_data(ramps(), index=bear_index())
    strat = make_strategy(list(ramps()), n_hold=2, rank_exit=2, regime=REGIME)
    res = run_backtest(strat, data)
    s = res.snapshots.set_index("signal_date")
    assert list(s["regime"]) == ["BULL", "BULL", "BEAR", "BULL", "BULL", "BULL"]
    assert s.loc[CAL[4], "entries"] == "A, B" and s.loc[CAL[9], "entries"] == ""
    assert set(s.loc[CAL[14], "exits"].split(", ")) == {"A", "B"} and s.loc[CAL[14], "n_held"] == 0
    assert s.loc[CAL[14], "entries"] == ""
    assert s.loc[CAL[14], "cash"] == pytest.approx(s.loc[CAL[14], "portfolio_value"])
    assert s.loc[CAL[19], "entries"] == "A, B" and s.loc[CAL[19], "n_held"] == 2
    t = res.trades
    assert list(t["exit_reason"]) == ["Regime", "Regime"] and (t["exit_date"] == CAL[14]).all()


# ----------------------------------------------------------- costs / cash ---

def test_costs_are_deducted_per_side_with_slippage_worsening_prices():
    data = make_data({"H": crash(0.06, 9, 0.6)})
    strat = with_costs(make_strategy(["H"], n_hold=1, rank_exit=1),
                       brokerage_pct=0.001, stt_pct=0.0005, other_pct=0.0005, slippage_pct=0.001)
    res = run_backtest(strat, data)
    fee, slip = 0.002, 0.001
    px_in = float(data.closes.at[CAL[4], "H"])
    eff_in = px_in * (1 + slip)
    unit = eff_in * (1 + fee)
    qty = math.floor(1_000_000 / unit)
    outlay = qty * unit
    px_out = float(data.closes.at[CAL[14], "H"])
    eff_out = px_out * (1 - slip)
    gross = qty * eff_out
    proceeds = gross * (1 - fee)

    t = res.trades.iloc[0]
    assert t["qty"] == qty and t["exit_reason"] == "SL"
    assert t["entry_price"] == pytest.approx(eff_in) and t["exit_price"] == pytest.approx(eff_out)
    assert t["cost"] == pytest.approx(outlay) and t["proceeds"] == pytest.approx(proceeds)
    assert t["pnl_inr"] == pytest.approx(proceeds - outlay)
    entry_costs = qty * eff_in * fee + qty * px_in * slip
    exit_costs = gross * fee + qty * px_out * slip
    assert t["entry_costs"] == pytest.approx(entry_costs) and t["exit_costs"] == pytest.approx(exit_costs)
    assert t["costs_paid"] == pytest.approx(entry_costs + exit_costs)
    assert res.final_value == pytest.approx(1_000_000 - outlay + proceeds)
    assert res.summary()["total_costs_paid"] == pytest.approx(entry_costs + exit_costs)


def test_zero_costs_by_default_and_costs_reduce_the_result():
    data = make_data(ramps())
    base = make_strategy(list(ramps()), n_hold=3)
    free = run_backtest(base, data)
    paid = run_backtest(with_costs(base, brokerage_pct=0.003, slippage_pct=0.002), data)
    assert base.costs.brokerage_pct == base.costs.stt_pct == base.costs.slippage_pct == base.costs.other_pct == 0.0
    assert paid.final_value < free.final_value


def test_cash_accrues_on_idle_cash_like_v1():
    data = make_data({"F": np.full(N, 100.0)})          # flat -> never eligible, cash stays idle
    strat = make_strategy(["F"], n_hold=3, cash_rate=0.05)
    res = run_backtest(strat, data)
    cash = list(res.snapshots["cash"])
    expected = [1_000_000.0]
    for _ in range(5):                                  # 7 calendar days between Fridays, compounded per event
        expected.append(expected[-1] * (1 + 0.05 / 365 * 7))
    assert cash == pytest.approx(expected)
    assert (res.snapshots["n_held"] == 0).all() and res.trades.empty
    # daily series: cash is a step function that only changes at events
    eq = res.equity_daily.set_index("date")
    assert eq.loc[CAL[4], "cash"] == pytest.approx(expected[0])
    assert eq.loc[CAL[8], "cash"] == pytest.approx(expected[0])          # no accrual between events
    assert eq.loc[CAL[9], "cash"] == pytest.approx(expected[1])


def test_next_open_accrues_cash_at_both_the_signal_and_the_fill_date():
    data = make_data({"F": np.full(N, 100.0)})
    strat = make_strategy(["F"], n_hold=3, cash_rate=0.05, execution={"fill": "next_open"})
    res = run_backtest(strat, data)
    # events: signal Fri (first, no accrual), fill Mon (+3 days), next signal Fri (+4), fill Mon (+3) ...
    c = 1_000_000.0 * (1 + 0.05 / 365 * 3)
    assert res.snapshots["cash"].iloc[0] == pytest.approx(c)
    c = c * (1 + 0.05 / 365 * 4) * (1 + 0.05 / 365 * 3)
    assert res.snapshots["cash"].iloc[1] == pytest.approx(c)


# ------------------------------------------------------ pending / windows ---

def test_last_signal_without_a_fill_date_is_recorded_as_pending():
    paths = ramps()
    paths["A"] = crash(0.05, 24, 0.1)                    # crashes after the t=24 signal, SL visible at t=29
    data = make_data(paths, open_factor=0.99)
    strat = make_strategy(list(paths), n_hold=3, execution={"fill": "next_open"})
    res = run_backtest(strat, data)
    last = res.snapshots.iloc[-1]
    assert last["signal_date"] == CAL[29] and pd.isna(last["fill_date"])
    p = res.pending
    row = p[(p["symbol"] == "A") & (p["action"] == "SELL")].iloc[0]
    assert row["reason"] == "SL" and row["status"] == "pending" and row["signal_date"] == CAL[29]
    assert "SELL A" in last["pending"] and last["n_pending"] >= 1
    assert "A" not in set(res.trades["symbol"])          # not executed
    assert "A" in set(res.open_positions["symbol"])      # still held
    assert (res.pending["signal_date"] == CAL[29]).all()


def test_signals_whose_fill_date_is_after_end_are_pending():
    data = make_data(ramps(), open_factor=0.99)
    strat = make_strategy(list(ramps()), n_hold=3, execution={"fill": "next_open"})
    res = run_backtest(strat, data, end=CAL[9])
    assert list(res.snapshots["signal_date"]) == [CAL[4], CAL[9]]
    assert res.equity_daily["date"].iloc[-1] == CAL[9]
    res2 = run_backtest(strat, data, start=CAL[0], end=CAL[4])
    assert res2.snapshots["fill_date"].isna().all() and set(res2.pending["action"]) == {"BUY"}
    assert list(res2.pending["symbol"]) == ["A", "B", "C"]


def test_start_date_skips_earlier_signals_and_warns_about_short_history():
    data = make_data(ramps())
    strat = make_strategy(list(ramps()), n_hold=3, score={"block": "momentum_score",
                                                          "params": {"lookbacks": [2], "weights": [1.0], "min_history": 6}})
    res = run_backtest(strat, data, start=CAL[9])
    assert res.snapshots["signal_date"].iloc[0] == CAL[9]
    assert res.equity_daily["date"].iloc[0] == CAL[9]
    short = run_backtest(make_strategy(list(ramps()), n_hold=3, score={"block": "momentum_score",
                         "params": {"lookbacks": [2], "weights": [1.0], "min_history": 20}}), data)
    assert any("min_history" in w for w in short.warnings)
    assert list(short.snapshots["n_held"].iloc[:3]) == [0, 0, 0]       # rows 5, 10, 15 < 20: nothing scored yet


def test_no_rebalance_dates_in_window_returns_an_empty_result_with_a_warning():
    res = run_backtest(make_strategy(list(ramps()), n_hold=3), make_data(ramps()), start="2030-01-01")
    assert res.trades.empty and res.snapshots.empty and res.equity_daily.empty
    assert res.final_value == 1_000_000 and any("no rebalance" in w for w in res.warnings)


def test_empty_price_data_raises_a_clear_error():
    empty = PriceFrames(closes=pd.DataFrame(index=pd.DatetimeIndex([])))
    with pytest.raises(BacktestError, match="data update"):
        run_backtest(make_strategy(["A"]), empty)


# --------------------------------------------------------- daily equity ---

def test_daily_equity_marks_to_market_on_close_with_forward_filled_gaps():
    paths = ramps()
    paths["A"][6] = np.nan                                # no bar for A on one held day
    data = make_data(paths)
    res = run_backtest(make_strategy(list(paths), n_hold=3), data)
    eq = res.equity_daily.set_index("date")
    pos = res.open_positions.set_index("symbol")
    qty = {s: int(pos.at[s, "qty"]) for s in "ABC"}
    cash = float(res.snapshots["cash"].iloc[0])
    closes = data.closes.ffill()
    for t in (4, 5, 6, 7, 8):                             # holdings fixed until the next event
        expected = sum(qty[s] * closes.at[CAL[t], s] for s in "ABC") + cash
        assert eq.at[CAL[t], "portfolio_value"] == pytest.approx(expected)
    assert closes.at[CAL[6], "A"] == data.closes.at[CAL[5], "A"]           # the gap really is forward filled
    assert list(eq.index) == list(CAL[4:])                                  # one row per trading day, from the first signal
    assert (eq["n_held"] == 3).all()
    assert eq["dd_pct"].max() == 0.0 and eq["norm_port"].iloc[0] == pytest.approx(100.0)


def test_benchmark_series_is_normalised_to_the_same_start():
    data = make_data(ramps(), index=np.linspace(200, 260, N))
    res = run_backtest(make_strategy(list(ramps()), n_hold=3), data)
    eq = res.equity_daily
    assert eq["norm_bm"].iloc[0] == pytest.approx(100.0)
    assert eq["norm_bm"].iloc[-1] == pytest.approx(float(data.index_close.iloc[-1] / data.index_close.iloc[4] * 100))
    assert eq["bm_close"].notna().all()


# ------------------------------------------------- lookahead / equivalence ---

def test_no_lookahead_changing_future_prices_does_not_change_earlier_results():
    base_paths = ramps()
    a = run_backtest(make_strategy(list(base_paths), n_hold=3), make_data(base_paths))
    mutated = {k: v.copy() for k, v in base_paths.items()}
    rng = np.random.default_rng(1)
    for k in mutated:
        mutated[k][15:] = rng.uniform(1, 1e4, N - 15)
    b = run_backtest(make_strategy(list(base_paths), n_hold=3), make_data(mutated))
    cutoff = CAL[14]
    sa = a.snapshots[a.snapshots["signal_date"] <= cutoff].reset_index(drop=True)
    sb = b.snapshots[b.snapshots["signal_date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(sa, sb)
    ea = a.equity_daily[a.equity_daily["date"] <= cutoff].reset_index(drop=True)
    eb = b.equity_daily[b.equity_daily["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(ea, eb)


@pytest.mark.parametrize("fill", ["same_close", "next_open"])
def test_suggest_equivalence_engine_reproduces_every_backtest_decision(fill):
    paths = ramps()
    paths["A"] = crash(0.05, 9, 1.0)
    paths["B"] = crash(0.04, 19, 0.6)
    data = make_data(paths, open_factor=0.995, index=bear_index())
    strat = make_strategy(list(paths), n_hold=3, rank_exit=3, regime=REGIME, execution={"fill": fill})
    res = run_backtest(strat, data, keep_decisions=True)
    assert len(res.decisions) == len(res.snapshots) == 6
    for d in res.decisions:
        # a "suggest" run on that date sees only the data up to the signal date
        cut = d.signal_date
        live = PriceFrames(closes=data.closes.loc[:cut], opens=data.opens.loc[:cut],
                           index_close=data.index_close.loc[:cut], calendar=data.calendar[data.calendar <= cut])
        again = engine.evaluate(strat, d.signal_date, d.holdings_before, live, cash=d.cash_before)
        pd.testing.assert_frame_equal(d.evaluation.trades_frame(), again.trades_frame())
        assert again.regime == d.evaluation.regime
    assert any(d.evaluation.by_action(engine.SELL) for d in res.decisions)      # the scenario exercised exits


# ----------------------------------------------------------------- output ---

def test_save_result_writes_raw_files_and_a_strategy_copy(tmp_path):
    data = make_data(ramps(), index=np.linspace(100, 130, N))
    strat = make_strategy(list(ramps()), n_hold=3)
    res = run_backtest(strat, data)
    out = save_result(res, strat, tmp_path / "run1", extra_meta={"note": "x"})
    for name in ("trades.csv", "snapshots.csv", "equity_daily.csv", "pending.csv", "open_positions.csv",
                 "strategy.yaml", "run_meta.json"):
        assert (out / name).is_file()
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["strategy"] == "synthetic" and meta["fill"] == "same_close" and meta["note"] == "x"
    assert meta["costs"]["brokerage_pct"] == 0.0 and "timestamp" in meta
    assert meta["summary"]["rebalances"] == 6
    assert list(pd.read_csv(out / "equity_daily.csv").columns) == list(res.equity_daily.columns)
    assert yaml.safe_load((out / "strategy.yaml").read_text())["name"] == "synthetic"
    with pytest.raises(FileExistsError):
        save_result(res, strat, out)


# -------------------------------------------------------------------- CLI ---

def _write_strategy_yaml(path):
    d = copy.deepcopy(BASE)
    d["universe"] = ["A", "B", "C", "D", "E", "F"]
    d["capital"]["n_hold"] = 3
    d["exits"] = [{"block": "hard_stop", "params": {"sl_pct": 0.15}},
                  {"block": "rank_rotation", "params": {"rank_exit": 3}}]
    path.write_text(yaml.safe_dump(d), encoding="utf-8")
    return path


def test_cli_backtest_with_empty_store_prints_run_data_update_and_exits_nonzero(tmp_path, capsys):
    yml = _write_strategy_yaml(tmp_path / "strategy.yaml")
    rc = run_cli.main(["backtest", str(yml), "--data-dir", str(tmp_path / "empty")])
    out = capsys.readouterr().out
    assert rc == 1 and "data update" in out


def test_cli_backtest_unknown_strategy_exits_nonzero(tmp_path, capsys):
    rc = run_cli.main(["backtest", str(tmp_path / "nope.yaml"), "--data-dir", str(tmp_path / "empty")])
    assert rc == 1 and "Error" in capsys.readouterr().out


def test_cli_backtest_on_a_store_writes_the_run_folder(tmp_path, capsys, monkeypatch):
    store = PriceStore(tmp_path / "store")
    idx = calendar()
    for sym, path in {**ramps(), "IDX": np.linspace(100, 130, N)}.items():
        close = pd.Series(path, index=idx)
        store.write(sym, pd.DataFrame({"open": close * 0.99, "high": close, "low": close * 0.98,
                                       "close": close, "volume": 1000.0}), source="test")
    runs = tmp_path / "runs"
    monkeypatch.setattr(run_cli.paths, "runs_dir", lambda: runs)
    yml = _write_strategy_yaml(tmp_path / "strategy.yaml")
    rc = run_cli.main(["backtest", str(yml), "--data-dir", str(tmp_path / "store"), "--fill", "next_open"])
    out = capsys.readouterr().out
    assert rc == 0, out
    folders = list(runs.iterdir())
    assert len(folders) == 1 and folders[0].name.startswith("synthetic_")
    meta = json.loads((folders[0] / "run_meta.json").read_text())
    assert meta["fill"] == "next_open" and meta["summary"]["rebalances"] == 6
    assert (folders[0] / "trades.csv").is_file() and (folders[0] / "equity_daily.csv").is_file()
    assert "Raw results written" in out
