"""Metrics on hand-computable series (no data files, no network)."""

import math

import numpy as np
import pandas as pd
import pytest

from core import metrics as M
from core.metrics import compute_metrics


def equity(dates, values, bm=None):
    df = pd.DataFrame({"date": pd.to_datetime(dates), "portfolio_value": np.asarray(values, dtype=float)})
    if bm is not None:
        df["bm_close"] = np.asarray(bm, dtype=float)
    return df


def snaps(dates, values, regimes=None, n_held=3):
    n = len(dates)
    return pd.DataFrame({
        "signal_date": pd.to_datetime(dates), "fill_date": pd.to_datetime(dates),
        "regime": regimes if regimes is not None else [None] * n,
        "n_held": [n_held] * n, "cash": [0.0] * n, "holdings_value": np.asarray(values, dtype=float),
        "portfolio_value": np.asarray(values, dtype=float), "holdings": ["A"] * n,
        "exits": [""] * n, "entries": [""] * n, "n_pending": [0] * n, "pending": [""] * n,
    })


def trade_table():
    return pd.DataFrame({
        "symbol": ["A", "B", "C", "D"], "category": ["Banks", "Banks", "IT", "IT"],
        "pnl_inr": [100.0, -50.0, 200.0, -100.0], "pnl_pct": [10.0, -5.0, 20.0, -10.0],
        "hold_days": [10, 20, 30, 40], "exit_reason": ["Rotation", "SL", "Rotation", "Trail"],
        "qty": [10, 10, 10, 10], "entry_price": [100.0, 100.0, 100.0, 100.0],
        "exit_price": [110.0, 95.0, 120.0, 90.0], "costs_paid": [1.0, 2.0, 3.0, 4.0],
    })


# ------------------------------------------------------------ return and drawdown ---

def test_cagr_over_exactly_four_years_is_two_to_the_quarter():
    # 2020-01-01 .. 2024-01-01 is 1461 days = 4 * 365.25, so years == 4.0 exactly
    eq = equity(["2020-01-01", "2024-01-01"], [100.0, 200.0])
    m = compute_metrics(eq, initial_capital=100.0)
    assert m.years == pytest.approx(4.0)
    assert m.cagr_pct == pytest.approx((2 ** 0.25 - 1) * 100)
    assert not m.short_history


def test_cagr_over_one_year_uses_calendar_days_over_365_25():
    eq = equity(["2020-01-01", "2021-01-01"], [100.0, 110.0])   # 366 days
    m = compute_metrics(eq, initial_capital=100.0)
    assert m.years == pytest.approx(366 / 365.25)
    assert m.cagr_pct == pytest.approx((1.1 ** (365.25 / 366) - 1) * 100)
    assert not m.short_history


def test_cagr_is_measured_from_initial_capital_not_the_first_daily_value():
    eq = equity(["2020-01-01", "2024-01-01"], [150.0, 200.0])
    m = compute_metrics(eq, initial_capital=100.0)
    assert m.cagr_pct == pytest.approx((2 ** 0.25 - 1) * 100)      # 100 -> 200, not 150 -> 200


def test_plus_ten_minus_five_steps_give_known_drawdown_dates():
    eq = equity(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], [100.0, 110.0, 104.5, 120.0])
    m = compute_metrics(eq, initial_capital=100.0)
    assert m.max_dd_pct == pytest.approx(-5.0)
    assert m.max_dd_peak_date == pd.Timestamp("2024-01-02")
    assert m.max_dd_trough_date == pd.Timestamp("2024-01-03")
    assert m.max_dd_recovery_date == pd.Timestamp("2024-01-04")
    assert m.drawdown.iloc[0] == 0 and m.drawdown.iloc[1] == 0
    assert m.drawdown.iloc[2] == pytest.approx(-5.0) and m.drawdown.iloc[3] == 0
    assert m.drawdown.index[2] == pd.Timestamp("2024-01-03")


def test_unrecovered_drawdown_has_no_recovery_date_and_calmar_is_cagr_over_dd():
    eq = equity(["2020-01-01", "2022-01-01", "2024-01-01"], [100.0, 200.0, 150.0])
    m = compute_metrics(eq, initial_capital=100.0)
    assert m.max_dd_pct == pytest.approx(-25.0)
    assert m.max_dd_recovery_date is None
    assert m.calmar == pytest.approx(m.cagr_pct / 25.0)


def test_alpha_is_cagr_difference_with_benchmark_max_drawdown():
    eq = equity(["2020-01-01", "2022-01-01", "2024-01-01"], [100.0, 200.0, 400.0], bm=[1000, 800, 1500])
    m = compute_metrics(eq, initial_capital=100.0)
    assert m.bm_cagr_pct == pytest.approx((1.5 ** 0.25 - 1) * 100)
    assert m.alpha_pct == pytest.approx(m.cagr_pct - m.bm_cagr_pct)
    assert m.bm_max_dd_pct == pytest.approx(-20.0)


def test_no_benchmark_column_gives_none():
    m = compute_metrics(equity(["2020-01-01", "2021-01-01"], [100, 110]), initial_capital=100.0)
    assert m.bm_cagr_pct is None and m.alpha_pct is None and m.bm_max_dd_pct is None


def test_annual_returns_chain_from_initial_capital():
    eq = equity(["2022-06-01", "2022-12-30", "2023-06-01", "2023-12-29", "2024-03-01"],
                [110.0, 120.0, 130.0, 150.0, 120.0])
    m = compute_metrics(eq, initial_capital=100.0)
    a = m.annual_returns.set_index("year")["return_pct"]
    assert a[2022] == pytest.approx(20.0)                      # 120 / 100 - 1
    assert a[2023] == pytest.approx((150 / 120 - 1) * 100)
    assert a[2024] == pytest.approx((120 / 150 - 1) * 100)


# ------------------------------------------------------------------ monthly ---

def test_monthly_table_and_sharpe_sortino_vol_follow_the_v1_formulas():
    dates = ["2023-01-31", "2023-02-28", "2023-03-31", "2023-04-28", "2023-05-31"]
    vals = [110.0, 104.5, 114.95, 108.0, 120.0]
    eq = equity(["2023-01-01", "2023-05-31"], [100.0, 120.0])
    m = compute_metrics(eq, snapshots=snaps(dates, vals), initial_capital=100.0)
    rets = np.array([vals[0] / 100 - 1] + [vals[i] / vals[i - 1] - 1 for i in range(1, 5)])
    assert m.monthly_returns.loc[2023, 1] == pytest.approx(10.0)
    assert m.monthly_returns.loc[2023, 2] == pytest.approx(-5.0)
    assert m.monthly_returns.loc[2023, 5] == pytest.approx(rets[4] * 100)
    assert math.isnan(m.monthly_returns.loc[2023, 6])
    mean, std = rets.mean(), rets.std(ddof=1)
    assert m.sharpe == pytest.approx((mean - 0.06 / 12) / std * math.sqrt(12))
    assert m.volatility_pct == pytest.approx(std * math.sqrt(12) * 100)
    assert m.win_rate_m_pct == pytest.approx(60.0)
    neg = rets[rets < 0]
    assert len(neg) == 2
    assert m.sortino == pytest.approx((mean * 12 - 0.06) / (neg.std(ddof=1) * math.sqrt(12)))
    assert m.n_months == 5 and m.n_rebalances == 5 and m.avg_n_held == 3
    assert m.max_dd_monthly_pct == pytest.approx((108.0 / 114.95 - 1) * 100)


def test_sortino_is_zero_with_a_single_negative_month_like_v1():
    eq = equity(["2023-01-01", "2023-04-30"], [100.0, 105.0])
    m = compute_metrics(eq, snapshots=snaps(["2023-01-31", "2023-02-28", "2023-03-31"], [110.0, 104.5, 120.0]),
                        initial_capital=100.0)
    assert m.sortino == 0.0 and m.sharpe != 0.0


def test_weekly_snapshots_collapse_to_the_last_snapshot_of_each_month():
    dates = ["2023-01-06", "2023-01-13", "2023-01-20", "2023-01-27", "2023-02-03", "2023-02-10"]
    vals = [101.0, 102.0, 103.0, 110.0, 111.0, 99.0]
    ms = M.monthly_series(snaps(dates, vals), 100.0)
    # the last snapshot of January is 2023-01-27 (110); February's last is 2023-02-10 (99)
    assert list(ms["portfolio_value"]) == [110.0, 99.0]
    assert ms["return_pct"].iloc[0] == pytest.approx(10.0)
    assert ms["return_pct"].iloc[1] == pytest.approx((99 / 110 - 1) * 100)
    rb = M.rebalance_series(snaps(dates, vals), 100.0)
    assert len(rb) == 6 and rb["return_pct"].iloc[0] == pytest.approx(1.0)


def test_bear_counts_and_periods():
    dates = ["2023-01-06", "2023-01-13", "2023-01-20", "2023-02-03", "2023-02-10"]
    reg = ["BULL", "BEAR", "BEAR", "BULL", "BEAR"]
    s = snaps(dates, [100, 99, 98, 99, 97], regimes=reg)
    m = compute_metrics(equity(["2023-01-06", "2023-02-17"], [100, 97]), snapshots=s, initial_capital=100.0)
    assert m.regime_enabled and m.bear_rebalances == 3 and m.bear_months == 2
    per = M.bear_periods(s, end=pd.Timestamp("2023-02-17"))
    assert per == [(pd.Timestamp("2023-01-13"), pd.Timestamp("2023-02-03")),
                   (pd.Timestamp("2023-02-10"), pd.Timestamp("2023-02-17"))]


def test_no_regime_means_bear_counts_are_none():
    m = compute_metrics(equity(["2023-01-06", "2023-02-17"], [100, 97]),
                        snapshots=snaps(["2023-01-06", "2023-02-10"], [100, 97]), initial_capital=100.0)
    assert not m.regime_enabled and m.bear_months is None and m.bear_rebalances is None


# ----------------------------------------------------------------- trades ---

def test_trade_statistics_on_a_small_table():
    eq = equity(["2022-01-01", "2024-01-01"], [100000.0, 120000.0])
    open_pos = pd.DataFrame({"qty": [5], "entry_price": [200.0]})
    m = compute_metrics(eq, trades=trade_table(), initial_capital=100000.0, open_positions=open_pos)
    assert m.n_trades == 4 and m.trade_win_rate_pct == 50.0
    assert m.avg_win_pct == pytest.approx(15.0) and m.avg_loss_pct == pytest.approx(-7.5)
    assert m.avg_win_inr == pytest.approx(150.0) and m.avg_loss_inr == pytest.approx(-75.0)
    assert m.profit_factor == pytest.approx(2.0)                 # 300 / 150
    assert m.avg_hold_days == 25 and m.avg_pnl_pct == pytest.approx(3.75)
    assert m.best_trade_pct == 20 and m.worst_trade_pct == -10
    assert m.exit_reasons == {"Rotation": 2, "SL": 1, "Trail": 1}
    assert (m.exit_sl, m.exit_trail, m.exit_regime, m.exit_rotation) == (1, 1, 0, 2)
    assert m.total_costs == pytest.approx(10.0)
    traded = 10 * (400.0 + 415.0) + 5 * 200.0
    assert m.traded_value == pytest.approx(traded)
    assert m.turnover_pct == pytest.approx(traded / np.mean([100000.0, 120000.0]) / m.years * 100)


def test_profit_factor_is_none_without_losses_and_category_win_rates():
    t = trade_table().iloc[[0, 2]]
    m = compute_metrics(equity(["2022-01-01", "2023-01-01"], [100, 110]), trades=t, initial_capital=100.0)
    assert m.profit_factor is None and m.trade_win_rate_pct == 100.0 and m.avg_loss_pct == 0.0
    cat = M.category_win_rates(trade_table())
    assert set(cat["category"]) == {"Banks", "IT"}
    assert cat.set_index("category").loc["Banks", "win_rate"] == 50.0
    assert M.category_win_rates(pd.DataFrame()).empty


# -------------------------------------------------------------- edge cases ---

def test_empty_inputs_do_not_crash_and_return_zeros():
    m = compute_metrics(pd.DataFrame(), initial_capital=1000.0)
    assert m.final_value == 1000.0 and m.cagr_pct == 0 and m.max_dd_pct == 0 and m.sharpe == 0
    assert m.n_trades == 0 and m.turnover_pct == 0 and m.profit_factor is None
    assert m.annual_returns.empty and m.monthly_returns.empty and m.drawdown.empty
    assert m.warnings
    d = m.to_dict()
    assert d["cagr_pct"] == 0 and "annual_returns" not in d
    compute_metrics(None, None, None, initial_capital=0.0)


def test_flat_equity_has_zero_risk_ratios_and_no_division_error():
    eq = equity(["2023-01-01", "2023-06-01", "2024-01-01"], [100.0, 100.0, 100.0])
    s = snaps(["2023-01-31", "2023-02-28", "2023-03-31"], [100.0, 100.0, 100.0])
    m = compute_metrics(eq, snapshots=s, initial_capital=100.0)
    assert m.cagr_pct == pytest.approx(0.0)
    assert m.sharpe == 0 and m.sortino == 0 and m.volatility_pct == 0 and m.calmar == 0
    assert m.max_dd_pct == 0 and m.max_dd_peak_date is None and m.win_rate_m_pct == 0


def test_single_month_and_single_day_series():
    m = compute_metrics(equity(["2023-01-02"], [110.0]), snapshots=snaps(["2023-01-02"], [110.0]),
                        initial_capital=100.0)
    assert m.years == 1.0 and m.sharpe == 0 and m.n_months == 1
    assert m.cagr_pct == pytest.approx(10.0)
    assert any("fewer than two monthly" in w for w in m.warnings)


def test_run_shorter_than_a_year_is_flagged_and_annualised_from_days():
    eq = equity(["2024-01-01", "2024-04-01"], [100.0, 110.0])   # 91 days
    m = compute_metrics(eq, initial_capital=100.0)
    assert m.short_history and any("less than one year" in w for w in m.warnings)
    assert m.cagr_pct == pytest.approx((1.1 ** (365.25 / 91) - 1) * 100)


def test_wiped_out_portfolio_gives_minus_100_cagr():
    m = compute_metrics(equity(["2023-01-01", "2024-01-01"], [100.0, 0.0]), initial_capital=100.0)
    assert m.cagr_pct == -100.0 and m.max_dd_pct == pytest.approx(-100.0)


def test_nan_and_text_values_are_tolerated():
    t = trade_table()
    t.loc[0, "pnl_pct"] = np.nan
    t["costs_paid"] = ["x", None, 3.0, 4.0]
    m = compute_metrics(equity(["2022-01-01", "2023-01-01"], [100, 110]), trades=t, initial_capital=100.0)
    assert m.n_trades == 4 and m.total_costs == pytest.approx(7.0)


def test_metrics_for_result_matches_compute_metrics():
    from core.backtest import run_backtest
    from tests.synth import N, make_data, make_strategy, ramp

    paths = {"A": ramp(0.05), "B": ramp(0.04), "C": ramp(0.03), "F": np.full(N, 100.0)}
    res = run_backtest(make_strategy(list(paths), n_hold=3), make_data(paths))
    a = M.metrics_for_result(res)
    b = compute_metrics(res.equity_daily, res.trades, res.snapshots, res.initial_capital, res.open_positions)
    assert a.to_dict() == b.to_dict()
    assert a.final_value == pytest.approx(res.final_value)
