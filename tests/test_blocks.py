"""Unit tests for the blocks (registry, score, ranking, filters, regime, exits).

All data is small and synthetic; every expected value is worked out by hand or by an
independent plain-Python formula stated next to the test. No I/O, no network.
"""

import math

import numpy as np
import pandas as pd
import pytest

from core import blocks
from core.blocks import ExitContext, base
from core.blocks.indicators import completed_month_end_closes, history, wilder_rsi


# ----------------------------------------------------------------------------- helpers
def daily(values, start="2020-01-01"):
    """Series of ``values`` on consecutive business days."""
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def monthly(values, current=None, start_year=2019, start_month=1):
    """Two rows per calendar month: day 10 (junk 999) and day 20 (the month-end close ``values[i]``).

    If ``current`` is given, two more rows are added in the NEXT month (day 5 = ``current``,
    day 6 = ``current``). Returns ``(series, as_of)`` where as_of is the last date.
    """
    dates, vals = [], []
    y, m = start_year, start_month
    for v in values:
        dates += [pd.Timestamp(y, m, 10), pd.Timestamp(y, m, 20)]
        vals += [999.0, float(v)]
        m += 1
        if m == 13:
            y, m = y + 1, 1
    if current is not None:
        dates += [pd.Timestamp(y, m, 5), pd.Timestamp(y, m, 6)]
        vals += [float(current), float(current)]
    s = pd.Series(vals, index=pd.DatetimeIndex(dates))
    return s, s.index[-1]


def ref_rsi(vals, period):
    """Independent plain-Python Wilder RSI: y_t = (1-a)*y_{t-1} + a*x_t, seeded with the first diff."""
    a = 1.0 / period
    out = [float("nan")]
    ag = al = None
    for i in range(1, len(vals)):
        d = vals[i] - vals[i - 1]
        g, l = max(d, 0.0), max(-d, 0.0)
        ag, al = (g, l) if ag is None else ((1 - a) * ag + a * g, (1 - a) * al + a * l)
        out.append(100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al))
    return out


# ----------------------------------------------------------------------------- RSI
def test_wilder_rsi_hand_computed():
    # period 2 -> alpha 0.5. Closes [10, 11, 10, 12]; diffs +1, -1, +2.
    # t1: avg_gain=1, avg_loss=0            -> loss 0 -> RSI 100
    # t2: avg_gain=.5*1+.5*0=0.5, avg_loss=.5*0+.5*1=0.5 -> RS 1 -> RSI 50
    # t3: avg_gain=.5*.5+.5*2=1.25, avg_loss=.5*.5+.5*0=0.25 -> RS 5 -> RSI 100-100/6
    out = wilder_rsi([10, 11, 10, 12], 2)
    assert math.isnan(out[0])
    assert out[1] == 100.0
    assert out[2] == pytest.approx(50.0)
    assert out[3] == pytest.approx(100 - 100 / 6)


def test_wilder_rsi_matches_independent_loop_period_14():
    vals = [44, 44.3, 44.1, 43.6, 44.3, 44.8, 45.1, 45.4, 45.8, 46.1, 45.9, 46.0,
            46.4, 46.2, 45.6, 46.2, 46.5, 46.3, 46.9, 47.2]
    got = wilder_rsi(vals, 14)
    exp = ref_rsi(vals, 14)
    assert math.isnan(got[0])
    np.testing.assert_allclose(got[1:], exp[1:], rtol=1e-12)


def test_wilder_rsi_all_down_is_zero_and_all_up_is_100():
    assert wilder_rsi([5, 4, 3, 2], 3)[-1] == pytest.approx(0.0)
    assert wilder_rsi([2, 3, 4, 5], 3)[-1] == 100.0


# ----------------------------------------------------------------------------- score
def _score_series(n=263):
    v = np.full(n, 100.0)
    v[n - 1] = 120.0       # today
    v[n - 1 - 21] = 110.0  # iloc[-22]
    v[n - 1 - 63] = 100.0  # iloc[-64]
    v[n - 1 - 126] = 80.0  # iloc[-127]
    v[n - 1 - 252] = 60.0  # iloc[-253]
    return daily(v)


def test_momentum_score_hand_computed():
    s = _score_series()
    # ret_1m=(120-110)/110*100, ret_3m=20, ret_6m=50, ret_12m=100
    exp = 0.15 * (10 / 110 * 100) + 0.40 * 20 + 0.30 * 50 + 0.15 * 100
    assert blocks.get_block("momentum_score")(s, s.index[-1]) == pytest.approx(exp)
    assert exp == pytest.approx(39.363636, abs=1e-6)


def test_momentum_score_uses_positional_index_on_own_non_nan_history():
    s = _score_series()
    dense = blocks.get_block("momentum_score")(s, s.index[-1])
    # A union calendar adds NaN-only rows (weekend dates here) inside the stock's range.
    # Positional lookbacks run on the stock's own non-NaN rows, so the score must not change.
    weekends = pd.Series(np.nan, index=pd.date_range(s.index[0], s.index[-1], freq="D").difference(s.index))
    assert len(weekends) > 50
    union = pd.concat([s, weekends]).sort_index()
    assert blocks.get_block("momentum_score")(union, s.index[-1]) == pytest.approx(dense)


def test_momentum_score_min_history_boundary():
    s = _score_series(262)
    assert not math.isnan(blocks.get_block("momentum_score")(s, s.index[-1]))      # exactly 262 rows
    short = s.iloc[1:]                                                              # 261 rows
    assert math.isnan(blocks.get_block("momentum_score")(short, short.index[-1]))


def test_momentum_score_custom_params():
    s = daily([100, 110, 121])
    sc = blocks.get_block("momentum_score")(s, s.index[-1], lookbacks=[1, 2], weights=[1.0, 0.5], min_history=3)
    # ret_1=(121-110)/110*100=10 ; ret_2=(121-100)/100*100=21 -> 10 + 0.5*21
    assert sc == pytest.approx(20.5)


# ----------------------------------------------------------------------------- ranking
def test_rank_table_ties_broken_alphabetically_and_rank_1_is_highest():
    t = blocks.rank_table(pd.Series({"ZED": 5.0, "ABC": 5.0, "MID": 5.0, "TOP": 9.0, "LOW": 1.0}))
    assert list(t.index) == ["TOP", "ABC", "MID", "ZED", "LOW"]
    assert list(t["rank"]) == [1, 2, 3, 4, 5]


def test_rank_table_drops_nan_scores_and_eligible_rank():
    scores = pd.Series({"A": 10.0, "B": 8.0, "C": 6.0, "D": 4.0, "N": np.nan})
    elig = pd.Series({"A": True, "B": False, "C": True, "D": True, "N": True})
    t = blocks.rank_table(scores, elig)
    assert "N" not in t.index
    assert list(t["rank"]) == [1, 2, 3, 4]
    assert t["eligible_rank"].to_dict()["A"] == 1
    assert math.isnan(t["eligible_rank"]["B"])
    assert t["eligible_rank"]["C"] == 2 and t["eligible_rank"]["D"] == 3


def test_exit_rank_follows_v1_eligible_pool_convention():
    scores = pd.Series({"A": 10.0, "B": 8.0, "C": 6.0, "D": 4.0, "E": 6.0})
    elig = pd.Series({"A": True, "B": False, "C": True, "D": True, "E": False})
    t = blocks.rank_table(scores, elig)
    assert blocks.exit_rank(t, "A") == 1
    assert blocks.exit_rank(t, "C") == 2            # its own eligible rank
    # B (not eligible, score 8): only A sorts before it -> 1 + 1 = 2
    assert blocks.exit_rank(t, "B") == 2
    # E (not eligible, score 6, ties with C): C sorts first alphabetically -> 1 + {A, C} = 3
    assert blocks.exit_rank(t, "E") == 3
    assert blocks.exit_rank(t, "NOT_SCORED") is None


def test_exit_rank_tie_with_alphabetically_earlier_ineligible_stock():
    scores = pd.Series({"A": 10.0, "B": 6.0, "C": 6.0})
    elig = pd.Series({"A": True, "B": False, "C": True})
    t = blocks.rank_table(scores, elig)
    assert blocks.exit_rank(t, "B") == 2   # sorts before C, so only A is ahead
    assert blocks.exit_rank(t, "C") == 2


# ----------------------------------------------------------------------------- monthly RSI gate
def test_completed_month_end_closes_excludes_current_month_and_takes_last_close():
    s, as_of = monthly([10, 11, 12], current=500)   # Jan, Feb, Mar completed; Apr current
    ords, closes = completed_month_end_closes(history(s, as_of), as_of)
    assert list(closes) == [10.0, 11.0, 12.0]       # last close of month = day 20, not the 999 junk
    assert len(ords) == 3


def test_monthly_rsi_boundary_50_inclusive():
    # period 1 (alpha=1): RSI = 100*g/(g+l) of the last month's change. +1 then -1 style: last diff
    # up 1 after a previous down 1 -> use closes [10, 9, 10]: last diff +1, loss 0 -> 100, so use [10, 11, 10]:
    # last diff -1 -> RSI 0. For exactly 50 we need g == l, impossible with a single diff at alpha=1;
    # use period 2 (alpha .5) with closes [10, 11, 10]: avg_gain=.5, avg_loss=.5 -> RS 1 -> RSI exactly 50.
    s, as_of = monthly([10, 11, 10], current=50)
    r = blocks.get_block("monthly_rsi_gate")(s, as_of, period=2)
    assert r.value == pytest.approx(50.0, abs=1e-12)
    assert r.passed is True                                         # 50 inclusive (default 50..70)
    assert blocks.get_block("monthly_rsi_gate")(s, as_of, period=2, rsi_min=50.0001).passed is False


def test_monthly_rsi_boundary_upper_inclusive():
    # period 1, closes [10, 12, 15]... last diff +3 only -> loss 0 -> RSI 100. Use period 2 (alpha .5)
    # closes [10, 9, 12]: diffs -1 (g0,l1), +3 (g3,l0): avg_gain=.5*0+.5*3=1.5, avg_loss=.5*1+0=0.5
    # -> RS 3 -> RSI exactly 75.
    s, as_of = monthly([10, 9, 12], current=1)
    blk = blocks.get_block("monthly_rsi_gate")
    r = blk(s, as_of, period=2, rsi_min=50, rsi_max=75)
    assert r.value == pytest.approx(75.0, abs=1e-12)
    assert r.passed is True                                          # 75 inclusive
    assert blk(s, as_of, period=2, rsi_min=50, rsi_max=74.999).passed is False
    # default band 50-70 rejects 75
    assert blk(s, as_of, period=2).passed is False


def test_monthly_rsi_default_needs_15_completed_month_ends():
    closes15 = [100, 101, 100, 101, 100, 101, 100, 101, 100, 101, 100, 101, 100, 101, 100]
    s15, as_of15 = monthly(closes15, current=1)                       # 15 completed month-ends
    r15 = blocks.get_block("monthly_rsi_gate")(s15, as_of15)
    assert r15.value == pytest.approx(ref_rsi(closes15, 14)[-1], rel=1e-12)
    assert 50 <= r15.value <= 70 and r15.passed is True
    s14, as_of14 = monthly(closes15[1:], current=1)                   # only 14 completed month-ends
    r14 = blocks.get_block("monthly_rsi_gate")(s14, as_of14)
    assert r14.passed is False and math.isnan(r14.value)


def test_monthly_rsi_counts_completed_months_only():
    # 14 completed months + the current month = 15 month-ends in total, but only 14 are completed -> FAIL.
    closes14 = [100, 101] * 7
    s, as_of = monthly(closes14, current=100.5)
    assert blocks.get_block("monthly_rsi_gate")(s, as_of).passed is False
    # And the current month's close never changes the result when there are enough completed months.
    closes15 = [100, 101] * 7 + [100]
    sa, ao = monthly(closes15, current=1.0)
    sb, bo = monthly(closes15, current=1e6)
    assert blocks.get_block("monthly_rsi_gate")(sa, ao) == blocks.get_block("monthly_rsi_gate")(sb, bo)


def test_monthly_rsi_as_of_on_last_day_of_month_still_excludes_that_month():
    closes = [100, 101] * 7 + [100]                                    # 15 completed months (Jan 2019..Mar 2020)
    s, _ = monthly(closes)
    extra = pd.Series([300.0], index=[pd.Timestamp(2020, 4, 30)])      # April month-end, as_of = Apr 30
    s2 = pd.concat([s, extra])
    r = blocks.get_block("monthly_rsi_gate")(s2, pd.Timestamp(2020, 4, 30))
    assert r.value == pytest.approx(ref_rsi(closes, 14)[-1], rel=1e-12)


# ----------------------------------------------------------------------------- DMA gate
def test_dma_gate_exactly_200_rows_and_199_rows():
    s200 = daily(np.arange(1, 201))                                    # mean = 100.5, price 200
    r = blocks.get_block("dma_gate")(s200, s200.index[-1])
    assert r.value == pytest.approx(100.5) and r.passed is True
    s199 = s200.iloc[1:]
    r = blocks.get_block("dma_gate")(s199, s199.index[-1])
    assert r.passed is False and math.isnan(r.value)


def test_dma_gate_price_equal_to_dma_fails_and_window_excludes_older_rows():
    flat = daily([10.0] * 200)
    assert blocks.get_block("dma_gate")(flat, flat.index[-1]).passed is False   # strict >
    # 201 rows: an old spike of 1000 is outside the last-200 window.
    s = daily([1000.0] + [10.0] * 199 + [12.0])
    r = blocks.get_block("dma_gate")(s, s.index[-1])
    assert r.value == pytest.approx((199 * 10 + 12) / 200)
    assert r.passed is True


# ----------------------------------------------------------------------------- near-high gate
def test_near_high_boundary_exactly_80_percent_passes():
    s = daily([100.0] + [90.0] * 250 + [80.0])                         # 252 rows, high 100, price 80
    r = blocks.get_block("near_high_gate")(s, s.index[-1])
    assert r.value == 100.0 and r.passed is True                        # 80 >= 100*(1-0.20)
    s2 = daily([100.0] + [90.0] * 250 + [79.99])
    assert blocks.get_block("near_high_gate")(s2, s2.index[-1]).passed is False


def test_near_high_window_is_last_252_including_today_and_needs_252_rows():
    # 253 rows: the first (200) falls outside the window, so the high is 100.
    s = daily([200.0] + [100.0] + [90.0] * 250 + [80.0])
    r = blocks.get_block("near_high_gate")(s, s.index[-1])
    assert r.value == 100.0 and r.passed is True
    short = daily([100.0] * 250 + [100.0])                              # 251 rows
    r = blocks.get_block("near_high_gate")(short, short.index[-1])
    assert r.passed is False and math.isnan(r.value)


# ----------------------------------------------------------------------------- regime
def test_regime_default_bull_with_fewer_than_200_rows():
    falling = daily(np.linspace(200, 1, 199))
    assert blocks.get_block("regime_filter")(falling, falling.index[-1]) == "BULL"
    assert blocks.get_block("regime_filter")(falling, falling.index[-1], default_bull=False) == "BEAR"


def test_regime_close_equal_to_dma_is_bear_and_above_is_bull():
    flat = daily([10.0] * 200)
    assert blocks.get_block("regime_filter")(flat, flat.index[-1]) == "BEAR"
    up = daily([10.0] * 199 + [11.0])                                   # dma = 10.005 < 11
    assert blocks.get_block("regime_filter")(up, up.index[-1]) == "BULL"
    down = daily([10.0] * 199 + [9.0])
    assert blocks.get_block("regime_filter")(down, down.index[-1]) == "BEAR"


def test_regime_exactly_200_rows_is_evaluated_not_defaulted():
    s = daily([10.0] * 199 + [9.0])                                     # exactly 200 rows, below DMA
    assert blocks.get_block("regime_filter")(s, s.index[-1]) == "BEAR"


# ----------------------------------------------------------------------------- exits
def _ctx(price, entry=100.0, peak=100.0, regime="BULL", rank=1):
    return ExitContext(price=price, entry_price=entry, peak_price=peak, regime=regime, exit_rank=rank)


ORDER = blocks.DEFAULT_EXIT_ORDER


def test_default_exit_order_is_sl_trail_regime_rotation():
    assert ORDER == ("hard_stop", "trailing_stop", "regime_exit", "rank_rotation")


def test_hard_stop_boundary():
    hs = blocks.get_block("hard_stop")
    assert hs(_ctx(75.0), sl_pct=0.25) is True       # price == entry*(1-0.25) -> sell (<=)
    assert hs(_ctx(75.01), sl_pct=0.25) is False


def test_trailing_stop_boundary():
    ts = blocks.get_block("trailing_stop")
    assert ts(_ctx(150.0, peak=200.0), trail_pct=0.25) is True     # 200*0.75 = 150 -> sell
    assert ts(_ctx(150.01, peak=200.0), trail_pct=0.25) is False


def test_regime_exit_and_rotation():
    assert blocks.get_block("regime_exit")(_ctx(100, regime="BEAR")) is True
    assert blocks.get_block("regime_exit")(_ctx(100, regime="BULL")) is False
    rot = blocks.get_block("rank_rotation")
    assert rot(_ctx(100, rank=6), rank_exit=6) is False             # rank == rank_exit is kept
    assert rot(_ctx(100, rank=7), rank_exit=6) is True
    assert rot(_ctx(100, rank=None), rank_exit=6) is True           # not ranked -> sell


def test_exit_priority_sl_over_trail_over_regime_over_rotation():
    # Everything fires: SL wins.
    assert blocks.first_exit(_ctx(70, entry=100, peak=100, regime="BEAR", rank=99), ORDER) == "SL"
    # No SL (price 90 > 85) but trail fires (peak 130*0.8=104), bear and bad rank too: Trail wins.
    assert blocks.first_exit(_ctx(90, entry=100, peak=130, regime="BEAR", rank=99), ORDER) == "Trail"
    # No stops, BEAR and bad rank: Regime wins.
    assert blocks.first_exit(_ctx(99, regime="BEAR", rank=99), ORDER) == "Regime"
    # Only rotation fires.
    assert blocks.first_exit(_ctx(99, regime="BULL", rank=7), ORDER) == "Rotation"
    # Nothing fires.
    assert blocks.first_exit(_ctx(99, regime="BULL", rank=3), ORDER) is None


def test_first_exit_honours_custom_order_and_params():
    ctx = _ctx(70, regime="BULL", rank=99)
    assert blocks.first_exit(ctx, ["rank_rotation", "hard_stop"]) == "Rotation"
    assert blocks.first_exit(ctx, [{"block": "hard_stop", "params": {"sl_pct": 0.5}}]) is None
    assert blocks.first_exit(ctx, [("hard_stop", {"sl_pct": 0.2})]) == "SL"


def test_filters_are_not_exit_triggers():
    # A held stock that would fail every entry filter is still held: no exit block looks at filters.
    assert blocks.first_exit(_ctx(99, regime="BULL", rank=2), ORDER) is None


# ----------------------------------------------------------------------------- registry / validation
def test_registry_lists_all_blocks_by_kind():
    assert blocks.list_blocks("score") == ["momentum_score"]
    assert blocks.list_blocks("entry_filter") == ["dma_gate", "monthly_rsi_gate", "near_high_gate"]
    assert blocks.list_blocks("regime") == ["regime_filter"]
    assert blocks.list_blocks("exit") == ["hard_stop", "rank_rotation", "regime_exit", "trailing_stop"]
    with pytest.raises(ValueError, match="unknown kind"):
        blocks.list_blocks("nope")


def test_unknown_block_name_and_wrong_kind_raise():
    with pytest.raises(ValueError, match=r"unknown block 'nope'.*registered blocks"):
        blocks.get_block("nope")
    with pytest.raises(ValueError, match="expected 'exit'"):
        blocks.get_block("dma_gate", "exit")
    with pytest.raises(ValueError, match="unknown block"):
        blocks.validate_spec("nope")


def test_unknown_and_missing_parameters_raise_clear_errors():
    with pytest.raises(ValueError, match=r"unknown parameter\(s\) \['bogus'\]"):
        blocks.get_block("dma_gate")(daily([1.0] * 5), None, bogus=1)
    with pytest.raises(ValueError, match=r"dma_gate.*unknown parameter"):
        blocks.validate_spec({"block": "dma_gate", "params": {"periodd": 5}}, "entry_filter")

    @base.define_block("_needs_x", "exit", params=[base.Param("x", doc="required")])
    def _needs_x(ctx, x):
        return False

    try:
        with pytest.raises(ValueError, match=r"missing required parameter\(s\) \['x'\]"):
            blocks.get_block("_needs_x").resolve({})
        assert blocks.get_block("_needs_x").resolve({"x": 1}) == {"x": 1}
        d = [b for b in blocks.describe() if b["name"] == "_needs_x"][0]
        assert d["params"][0]["required"] is True
    finally:
        base.unregister("_needs_x")


def test_duplicate_registration_and_bad_kind_raise():
    with pytest.raises(ValueError, match="already registered"):
        base.register(base.Block("dma_gate", "entry_filter", lambda: None))
    with pytest.raises(ValueError, match="unknown kind"):
        base.register(base.Block("zzz", "weird", lambda: None))


@pytest.mark.parametrize(
    "name,params,msg",
    [
        ("hard_stop", {"sl_pct": 1.5}, "strictly between 0 and 1"),
        ("hard_stop", {"sl_pct": 0}, "strictly between 0 and 1"),
        ("trailing_stop", {"trail_pct": "x"}, "strictly between 0 and 1"),
        ("rank_rotation", {"rank_exit": 0}, "integer >= 1"),
        ("rank_rotation", {"rank_exit": 2.5}, "integer >= 1"),
        ("rank_rotation", {"rank_exit": True}, "integer >= 1"),
        ("dma_gate", {"period": -1}, "integer >= 1"),
        ("near_high_gate", {"pct": 1.0}, "strictly between 0 and 1"),
        ("monthly_rsi_gate", {"rsi_min": 80, "rsi_max": 60}, "'rsi_min' must be <= 'rsi_max'"),
        ("monthly_rsi_gate", {"rsi_max": 101}, "between 0 and 100"),
        ("momentum_score", {"lookbacks": [21, 63], "weights": [1.0]}, "same length"),
        ("momentum_score", {"min_history": 100}, "greater than the largest lookback"),
        ("momentum_score", {"lookbacks": []}, "non-empty"),
        ("regime_filter", {"default_bull": "yes"}, "true or false"),
        ("regime_filter", {"index_symbol": ""}, "non-empty string"),
    ],
)
def test_parameter_value_validation(name, params, msg):
    with pytest.raises(ValueError, match=msg):
        blocks.get_block(name).resolve(params)


def test_describe_lists_name_kind_params_defaults():
    d = {b["name"]: b for b in blocks.describe()}
    assert set(d) >= {"momentum_score", "monthly_rsi_gate", "dma_gate", "near_high_gate",
                      "regime_filter", "hard_stop", "trailing_stop", "regime_exit", "rank_rotation"}
    assert d["momentum_score"]["kind"] == "score"
    defaults = {p["name"]: p["default"] for p in d["momentum_score"]["params"]}
    assert defaults == {"lookbacks": [21, 63, 126, 252], "weights": [0.15, 0.40, 0.30, 0.15], "min_history": 262}
    assert {p["name"]: p["default"] for p in d["monthly_rsi_gate"]["params"]} == {"period": 14, "rsi_min": 50, "rsi_max": 70}
    assert {p["name"]: p["default"] for p in d["dma_gate"]["params"]} == {"period": 200}
    assert {p["name"]: p["default"] for p in d["near_high_gate"]["params"]} == {"lookback": 252, "pct": 0.20}
    assert {p["name"]: p["default"] for p in d["regime_filter"]["params"]} == {
        "index_symbol": "^CRSLDX", "dma_period": 200, "default_bull": True}
    assert d["hard_stop"]["params"][0]["default"] == 0.15 and d["hard_stop"]["reason"] == "SL"
    assert d["trailing_stop"]["params"][0]["default"] == 0.20 and d["trailing_stop"]["reason"] == "Trail"
    assert d["regime_exit"]["params"] == [] and d["regime_exit"]["reason"] == "Regime"
    assert d["rank_rotation"]["params"][0]["default"] == 6 and d["rank_rotation"]["reason"] == "Rotation"
    assert all(b["doc"] for b in d.values())
    kinds = [b["kind"] for b in blocks.describe()]
    assert kinds == sorted(kinds, key=base.KINDS.index)
    assert [b["name"] for b in blocks.describe("exit")] == ["hard_stop", "rank_rotation", "regime_exit", "trailing_stop"]


def test_spec_forms_are_equivalent():
    a = blocks.validate_spec("hard_stop", "exit")[1]
    b = blocks.validate_spec(("hard_stop", {}), "exit")[1]
    c = blocks.validate_spec({"block": "hard_stop"}, "exit")[1]
    assert a == b == c == {"sl_pct": 0.15}
    with pytest.raises(ValueError, match="cannot read block spec"):
        blocks.validate_spec(42)
    with pytest.raises(ValueError, match="must have key 'block'"):
        blocks.validate_spec({"name": "hard_stop"})


# ----------------------------------------------------------------------------- no look-ahead
def test_blocks_ignore_rows_after_as_of():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2018-01-01", periods=700)
    base_s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, len(idx)))), index=idx)
    as_of = idx[500]
    past = base_s.iloc[:501]
    future = base_s.copy()
    future.iloc[501:] = rng.uniform(1, 1e5, len(idx) - 501)            # garbage future
    for name, kw in [("momentum_score", {}), ("monthly_rsi_gate", {}), ("dma_gate", {}),
                     ("near_high_gate", {}), ("regime_filter", {})]:
        blk = blocks.get_block(name)
        a, b = blk(past, as_of, **kw), blk(future, as_of, **kw)
        assert (a == b) or (isinstance(a, float) and math.isnan(a) and math.isnan(b)), name
