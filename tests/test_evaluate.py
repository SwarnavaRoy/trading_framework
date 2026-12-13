"""Tests for ``evaluate_universe`` (per-stock table as of a date) on small synthetic panels."""

import numpy as np
import pandas as pd
import pytest

from core import blocks

# Loose filters so tiny synthetic panels can pass: 3-bar DMA, 5-bar high, 2-period RSI band 0-100.
SCORE = {"block": "momentum_score", "params": {"lookbacks": [2], "weights": [1.0], "min_history": 5}}
FILTERS = [
    {"block": "near_high_gate", "params": {"lookback": 5, "pct": 0.20}},
    {"block": "dma_gate", "params": {"period": 3}},
]


def panel(cols, n=8):
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({k: pd.Series(v, index=idx, dtype=float) for k, v in cols.items()})


def test_table_scores_ranks_and_filters_hand_computed():
    df = panel({
        "UP": [100, 101, 102, 103, 104, 105, 106, 110],      # ret2 = (110-105)/105*100
        "FLAT": [100.0] * 8,                                  # score 0, price == dma -> fails dma
        "DOWN": [110, 109, 108, 107, 106, 105, 104, 90],      # sharp drop: still within 20% of its high, but below its DMA
    })
    ev = blocks.evaluate_universe(df, df.index[-1], score=SCORE, entry_filters=FILTERS)
    t = ev.table
    assert list(t.index) == ["UP", "FLAT", "DOWN"]
    assert t.loc["UP", "score"] == pytest.approx(5 / 105 * 100)
    assert t.loc["DOWN", "score"] == pytest.approx((90 - 105) / 105 * 100)
    assert list(t["rank"]) == [1, 2, 3]
    # UP: high of last 5 = 110, price 110; dma(3) = (105+106+110)/3 = 107 < 110
    assert bool(t.loc["UP", "passes_all"]) is True
    assert t.loc["UP", "dma_gate_value"] == pytest.approx(107.0)
    # FLAT: price == dma -> fail
    assert bool(t.loc["FLAT", "pass_dma_gate"]) is False
    # DOWN: dma(3) = (105+104+90)/3 = 99.67 > 90 -> fail
    assert bool(t.loc["DOWN", "pass_dma_gate"]) is False
    assert t.loc["UP", "eligible_rank"] == 1 and np.isnan(t.loc["FLAT", "eligible_rank"])
    assert ev.eligible() == ["UP"]
    assert ev.exit_rank("FLAT") == 2        # not eligible: only UP sorts before it
    assert ev.exit_rank("MISSING") is None
    assert ev.regime is None


def test_alphabetical_tie_break_in_table():
    df = panel({"BBB": [1, 2, 3, 4, 5, 6, 7, 8], "AAA": [1, 2, 3, 4, 5, 6, 7, 8]})
    ev = blocks.evaluate_universe(df, df.index[-1], score=SCORE, entry_filters=FILTERS)
    assert list(ev.table.index) == ["AAA", "BBB"]
    assert list(ev.table["rank"]) == [1, 2]


def test_unscored_stock_excluded_and_real_close_flag():
    df = panel({"OK": [1, 2, 3, 4, 5, 6, 7, 8], "NEW": [np.nan] * 5 + [5, 6, 7]})
    ev = blocks.evaluate_universe(df, df.index[-1], score=SCORE, entry_filters=FILTERS)
    assert list(ev.table.index) == ["OK"]                      # NEW has 3 rows < min_history 5
    stale = df.copy()
    stale.loc[stale.index[-1], "OK"] = np.nan                  # no bar today: forward price, not a real close
    ev = blocks.evaluate_universe(stale, stale.index[-1], score=SCORE, entry_filters=FILTERS)
    assert bool(ev.table.loc["OK", "real_close_today"]) is False
    assert ev.table.loc["OK", "price"] == 7.0


def test_regime_is_returned_and_needs_index():
    df = panel({"A": [1, 2, 3, 4, 5, 6, 7, 8]})
    idx_close = pd.Series([10.0] * 5, index=df.index[:5])
    reg = {"block": "regime_filter", "params": {"dma_period": 5}}
    ev = blocks.evaluate_universe(df, df.index[4], score=SCORE, entry_filters=FILTERS,
                                  index_close=idx_close, regime=reg)
    assert ev.regime == "BEAR"                                  # close == dma
    with pytest.raises(ValueError, match="index_close"):
        blocks.evaluate_universe(df, df.index[4], score=SCORE, entry_filters=FILTERS, regime=reg)


def test_bad_specs_raise_value_error():
    df = panel({"A": [1, 2, 3, 4, 5, 6, 7, 8]})
    with pytest.raises(ValueError, match="unknown parameter"):
        blocks.evaluate_universe(df, df.index[-1], entry_filters=[{"block": "dma_gate", "params": {"x": 1}}])
    with pytest.raises(ValueError, match="expected 'entry_filter'"):
        blocks.evaluate_universe(df, df.index[-1], entry_filters=["hard_stop"])


def test_empty_result_when_nothing_is_scored():
    df = panel({"A": [1, 2, 3]}, n=3)
    ev = blocks.evaluate_universe(df, df.index[-1], score=SCORE, entry_filters=FILTERS)
    assert ev.table.empty and ev.eligible() == []


def test_no_lookahead_adding_future_rows_does_not_change_results():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2018-01-01", periods=600)
    cols = {s: 100 * np.exp(np.cumsum(rng.normal(0.0006, 0.012, len(idx)))) for s in ["AAA", "BBB", "CCC", "DDD"]}
    full = pd.DataFrame(cols, index=idx)
    index_close = full["AAA"]
    as_of = idx[400]
    past = full.loc[:as_of]
    garbage = full.copy()
    garbage.loc[idx[401]:] = rng.uniform(1, 1e6, size=garbage.loc[idx[401]:].shape)
    a = blocks.evaluate_universe(past, as_of, index_close=index_close.loc[:as_of], regime="regime_filter")
    b = blocks.evaluate_universe(garbage, as_of, index_close=garbage["AAA"], regime="regime_filter")
    pd.testing.assert_frame_equal(a.table, b.table)
    assert a.regime == b.regime
    assert len(a.table) == 4
