"""Engine tests: one evaluation step on small synthetic panels with hand-checkable answers.

Strategy used (see ``tests/synth.py``): score = 2-day percent return, entry filters = within 20% of
the 3-bar high and above the 3-bar DMA, SL 15%, trail 20%, rotation at ``rank_exit``. A pure ramp
``100 * (1 + g) ** t`` always passes both filters (price == high, price > DMA); a flat stock fails
the DMA gate (price == DMA, not strictly above), so it is never eligible.
"""

import math

import numpy as np
import pandas as pd
import pytest

from core import engine
from core.engine import BUY, HOLD, SELL, Holding, evaluate
from tests.synth import FRIDAYS, N, bear_index, calendar, make_data, make_strategy, ramp

CAL = calendar()
REGIME = {"block": "regime_filter", "params": {"dma_period": 3}, "exit_all": True, "skip_entries": True}


def ramps():
    return {"A": ramp(0.05), "B": ramp(0.04), "C": ramp(0.03), "D": ramp(0.02), "E": ramp(0.01), "F": np.full(N, 100.0)}


def hold(qty, entry, peak=None, when=0):
    return {"qty": qty, "entry_price": entry, "entry_date": CAL[when], "peak_price": peak if peak is not None else entry}


def by_symbol(res):
    return {t.symbol: t for t in res.trades}


def test_ranking_picks_the_strongest_and_sizes_equal_weight():
    data = make_data(ramps())
    strat = make_strategy(list(ramps()), n_hold=3)
    res = evaluate(strat, CAL[4], {}, data, cash=1_000_000)
    buys = res.by_action(BUY)
    assert [t.symbol for t in buys] == ["A", "B", "C"]            # D (rank 4) is outside rank_exit=3; F never eligible
    assert [t.rank for t in buys] == [1, 2, 3]
    alloc = 1_000_000 / 3
    assert res.allocation == pytest.approx(alloc)
    for t in buys:
        px = float(data.closes.at[CAL[4], t.symbol])
        assert t.ref_price == pytest.approx(px)
        assert t.qty == math.floor(alloc / px)
        assert t.target_weight == pytest.approx(1 / 3)
        assert t.reason == "Entry"
    assert res.regime is None and res.by_action(SELL) == [] and res.by_action(HOLD) == []


def test_without_cash_the_trade_list_has_no_quantities():
    data = make_data(ramps())
    res = evaluate(make_strategy(list(ramps()), n_hold=3), CAL[4], {}, data)
    buys = res.by_action(BUY)
    assert [t.symbol for t in buys] == ["A", "B", "C"]
    assert all(t.qty is None for t in buys) and res.allocation is None


def test_hard_stop_beats_everything_and_reports_reason_SL():
    paths = ramps()
    paths["H"] = np.concatenate([np.full(9, 100.0), np.full(N - 9, 80.0)])
    data = make_data(paths)
    strat = make_strategy(list(paths), n_hold=3)
    res = evaluate(strat, CAL[9], {"H": hold(100, 100.0)}, data, cash=0.0)
    t = by_symbol(res)["H"]
    assert t.action == SELL and t.reason == "SL"
    assert t.ref_price == 80.0 and t.pnl_pct == pytest.approx(-20.0)


def test_trailing_stop_uses_ratcheted_peak_and_reports_Trail():
    paths = ramps()
    paths["H"] = np.concatenate([np.full(9, 100.0), np.full(N - 9, 118.0)])
    data = make_data(paths)
    strat = make_strategy(list(paths), n_hold=3)
    # peak 150 -> 150 * 0.8 = 120 >= 118 -> Trail ; entry 100 -> 118 is far above the 15% stop
    res = evaluate(strat, CAL[9], {"H": hold(100, 100.0, peak=150.0)}, data, cash=0.0)
    t = by_symbol(res)["H"]
    assert (t.action, t.reason, t.peak_price) == (SELL, "Trail", 150.0)
    # a peak of 140 -> 112 < 118: not stopped (rotation may still apply, so use a strong ramp holding instead)
    ok = evaluate(strat, CAL[9], {"A": hold(100, 100.0, peak=140.0)}, data, cash=0.0)
    assert by_symbol(ok)["A"].action == HOLD


def test_peak_is_ratcheted_with_the_signal_price_and_input_is_not_mutated():
    data = make_data(ramps())
    strat = make_strategy(list(ramps()), n_hold=3)
    holdings = {"A": hold(10, 100.0, peak=100.0)}
    res = evaluate(strat, CAL[4], holdings, data, cash=0.0)
    assert res.holdings["A"].peak_price == pytest.approx(float(data.closes.at[CAL[4], "A"]))
    assert holdings["A"]["peak_price"] == 100.0                      # caller's dict untouched
    assert isinstance(res.holdings["A"], Holding)


def test_rotation_when_exit_rank_exceeds_rank_exit_uses_the_eligible_pool():
    paths = ramps()
    paths["A"] = np.concatenate([ramp(0.05)[:10], np.full(N - 10, ramp(0.05)[9])])  # A goes flat at t=10
    data = make_data(paths)
    strat = make_strategy(list(paths), n_hold=2, rank_exit=2)
    res = evaluate(strat, CAL[14], {"A": hold(10, ramp(0.05)[4], peak=ramp(0.05)[9]), "B": hold(10, ramp(0.04)[4])}, data, cash=0.0)
    t = by_symbol(res)
    assert (t["A"].action, t["A"].reason, t["A"].rank) == (SELL, "Rotation", 5)   # not eligible: B, C, D, E sort before it
    assert (t["B"].action, t["B"].rank) == (HOLD, 1)
    buys = res.by_action(BUY)
    assert [x.symbol for x in buys] == ["C"]                                       # slot freed; funded by A's sale proceeds
    assert buys[0].qty == math.floor(res.allocation / buys[0].ref_price) and buys[0].qty >= 1
    res2 = evaluate(strat, CAL[14], {"A": hold(10, ramp(0.05)[4], peak=ramp(0.05)[9]), "B": hold(10, ramp(0.04)[4])}, data)
    assert [x.symbol for x in res2.by_action(BUY)] == ["C"]                        # rank 2 <= rank_exit, slot freed


def test_unscored_holding_is_sold_by_rotation_with_a_warning():
    data = make_data(ramps())
    strat = make_strategy(list(ramps()), n_hold=3)
    res = evaluate(strat, CAL[9], {"ZZZ": hold(5, 50.0)}, data, cash=0.0)
    t = by_symbol(res)["ZZZ"]
    assert (t.action, t.reason, t.rank) == (SELL, "Rotation", None)
    assert any("ZZZ" in w for w in res.warnings)


def test_entry_sizing_uses_value_after_exits_and_skips_unaffordable_candidates():
    data = make_data(ramps())
    strat = make_strategy(list(ramps()), n_hold=3)
    a4 = float(data.closes.at[CAL[4], "A"])
    res = evaluate(strat, CAL[4], {"A": hold(1000, a4)}, data, cash=100_000)
    alloc = (1000 * a4 + 100_000) / 3
    assert res.allocation == pytest.approx(alloc)
    buys = res.by_action(BUY)
    b4 = float(data.closes.at[CAL[4], "B"])
    # B: floor(alloc / b4) shares fit in the 100k cash; afterwards C no longer fits, and neither does D (rank 4 > limit)
    assert [t.symbol for t in buys] == ["B"]
    assert buys[0].qty == math.floor(alloc / b4)
    holds = res.by_action(HOLD)
    assert [t.symbol for t in holds] == ["A"] and holds[0].target_weight == pytest.approx(1000 * a4 / (1000 * a4 + 100_000))


def test_candidate_without_a_real_close_today_is_not_bought():
    paths = ramps()
    a = paths["A"].copy()
    a[9] = np.nan                                                   # no bar on the signal date: forward price only
    paths["A"] = a
    data = make_data(paths)
    res = evaluate(make_strategy(list(paths), n_hold=2, rank_exit=3), CAL[9], {}, data, cash=1_000_000)
    assert [t.symbol for t in res.by_action(BUY)] == ["B", "C"]
    assert bool(res.table.loc["A", "real_close_today"]) is False


def test_quantity_below_one_is_skipped():
    data = make_data(ramps())
    res = evaluate(make_strategy(list(ramps()), n_hold=3), CAL[4], {}, data, cash=100.0)
    assert res.by_action(BUY) == []


# ---------------------------------------------------------------- regime ---

def regime_data(index=None):
    return make_data(ramps(), index=bear_index() if index is None else index)


def test_bear_regime_sells_everything_with_reason_Regime_and_skips_entries():
    data = regime_data()
    strat = make_strategy(list(ramps()), n_hold=2, rank_exit=2, regime=REGIME)
    held = {"A": hold(10, 100.0), "B": hold(10, 100.0)}
    res = evaluate(strat, CAL[14], held, data, cash=1_000_000)
    assert res.regime == "BEAR"
    assert {t.symbol: (t.action, t.reason) for t in res.trades} == {"A": (SELL, "Regime"), "B": (SELL, "Regime")}
    assert res.by_action(BUY) == []


def test_sl_label_wins_over_regime_when_both_apply():
    paths = ramps()
    paths["H"] = np.full(N, 80.0)
    data = make_data(paths, index=bear_index())
    strat = make_strategy(list(paths), n_hold=3, regime=REGIME)
    res = evaluate(strat, CAL[14], {"H": hold(10, 100.0), "A": hold(10, 100.0)}, data, cash=0.0)
    t = by_symbol(res)
    assert t["H"].reason == "SL" and t["A"].reason == "Regime"


def test_bull_regime_behaves_like_no_regime():
    data = regime_data()
    plain = make_strategy(list(ramps()), n_hold=3)
    with_regime = make_strategy(list(ramps()), n_hold=3, regime=REGIME)
    a = evaluate(plain, CAL[9], {}, data, cash=1_000_000)
    b = evaluate(with_regime, CAL[9], {}, data, cash=1_000_000)
    assert b.regime == "BULL"
    pd.testing.assert_frame_equal(a.trades_frame(), b.trades_frame())


def test_no_regime_section_ignores_a_bear_index():
    data = regime_data()
    strat = make_strategy(list(ramps()), n_hold=2, rank_exit=2)
    res = evaluate(strat, CAL[14], {"A": hold(10, 100.0), "B": hold(10, 100.0)}, data, cash=0.0)
    assert res.regime is None
    assert all(t.reason != "Regime" for t in res.trades)


def test_regime_strategy_without_index_data_raises_a_clear_error():
    data = make_data(ramps())
    strat = make_strategy(list(ramps()), n_hold=2, regime=REGIME)
    with pytest.raises(ValueError, match="index closes"):
        evaluate(strat, CAL[9], {}, data, cash=0.0)


# ----------------------------------------------------------- no lookahead ---

def test_no_lookahead_mutating_future_rows_does_not_change_the_result():
    rng = np.random.default_rng(7)
    paths = ramps()
    data = make_data(paths, index=bear_index())
    strat = make_strategy(list(paths), n_hold=3, regime=REGIME)
    held = {"A": hold(10, 100.0), "D": hold(10, 100.0, peak=130.0)}
    as_of = CAL[14]
    base = evaluate(strat, as_of, held, data, cash=500_000)

    future = data.closes.index > as_of
    junk_closes = data.closes.copy()
    junk_closes.loc[future] = rng.uniform(1, 1e5, size=junk_closes.loc[future].shape)
    junk_index = data.index_close.copy()
    junk_index.loc[junk_index.index > as_of] = rng.uniform(1, 1e5, size=int(future.sum()))
    mutated = make_data({c: junk_closes[c].to_numpy() for c in junk_closes}, index=junk_index.to_numpy())
    again = evaluate(strat, as_of, held, mutated, cash=500_000)

    pd.testing.assert_frame_equal(base.trades_frame(), again.trades_frame())
    pd.testing.assert_frame_equal(base.table, again.table)
    assert base.regime == again.regime and base.prices == again.prices


def test_dict_and_holding_inputs_are_equivalent():
    data = make_data(ramps())
    strat = make_strategy(list(ramps()), n_hold=3)
    d = {"A": hold(10, 100.0, peak=120.0)}
    h = {"A": Holding(qty=10, entry_price=100.0, entry_date=CAL[0], peak_price=120.0)}
    pd.testing.assert_frame_equal(
        evaluate(strat, CAL[9], d, data, cash=1e5).trades_frame(),
        evaluate(strat, CAL[9], h, data, cash=1e5).trades_frame(),
    )
    with pytest.raises(ValueError, match="missing"):
        engine.to_holding({"qty": 1})


def test_exit_order_inserts_regime_exit_before_rotation():
    strat = make_strategy(list(ramps()), n_hold=2, regime=REGIME)
    names = [n for n, _ in engine.ordered_exit_specs(strat)]
    assert names == ["hard_stop", "trailing_stop", "regime_exit", "rank_rotation"]
    assert [n for n, _ in engine.ordered_exit_specs(make_strategy(list(ramps()), n_hold=2))] == [
        "hard_stop", "trailing_stop", "rank_rotation"]
