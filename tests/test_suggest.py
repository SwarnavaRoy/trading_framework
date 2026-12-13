"""Suggest mode on synthetic panels (``tests/synth.py``): rows, reasons, sizing, warnings, outputs, and the
SUGGEST-EQUIVALENCE check against the backtest. No data files, no network."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from core.backtest import run_backtest
from core.engine import BUY, HOLD, SELL
from core.pricedata import PriceFrames
from core.suggest import SuggestError, suggest
from tests.synth import N, bear_index, calendar, make_data, make_strategy, ramp

CAL = calendar()
REGIME = {"block": "regime_filter", "params": {"dma_period": 3}, "exit_all": True, "skip_entries": True}
NEXT_OPEN = {"fill": "next_open"}
TODAY_OK = CAL[N - 1] + pd.Timedelta(days=3)  # the Monday after the last stored Friday: data is current


def ramps():
    return {"A": ramp(0.05), "B": ramp(0.04), "C": ramp(0.03), "D": ramp(0.02), "E": ramp(0.01), "F": np.full(N, 100.0)}


def hold(qty, entry, peak=None, when=0):
    return {"qty": qty, "entry_price": entry, "entry_date": CAL[when], "peak_price": peak if peak is not None else entry}


def strat(paths=None, n_hold=3, **kw):
    kw.setdefault("execution", NEXT_OPEN)
    return make_strategy(list(paths or ramps()), n_hold=n_hold, **kw)


def rows(rep):
    return {r.symbol: r for r in rep.rows}


# ------------------------------------------------------------ empty portfolio ---

def test_empty_portfolio_gives_top_ranked_buys_with_floor_quantities():
    data = make_data(ramps())
    rep = suggest(strat(), data, {}, 1_000_000, as_of=CAL[9], today=TODAY_OK)
    buys = [r for r in rep.rows if r.action == BUY]
    assert [r.symbol for r in buys] == ["A", "B", "C"] and [r.rank for r in buys] == [1, 2, 3]
    for r in buys:
        px = float(data.closes.at[CAL[9], r.symbol])
        assert r.reason == "New entry" and r.ref_price == pytest.approx(px)
        assert r.qty == math.floor(1_000_000 / 3 / px) and r.qty >= 1
        assert r.value == pytest.approx(r.qty * px)
        assert r.pnl_pct is None and r.sl_dist_pct is None      # nothing held yet
    assert rep.cash == 1_000_000 and rep.holdings_value == 0 and rep.portfolio_value == 1_000_000
    assert rep.allocation == pytest.approx(1_000_000 / 3)
    assert rep.counts() == {BUY: 3, SELL: 0, HOLD: 0}


def test_buy_skipped_when_less_than_one_share_or_not_enough_cash():
    data = make_data(ramps())
    rep = suggest(strat(), data, {}, 100.0, as_of=CAL[9], today=TODAY_OK)
    assert [r for r in rep.rows if r.action == BUY] == []
    assert any("slots stay empty" in n for n in rep.notes)


def test_as_of_defaults_to_the_last_stored_trading_day():
    rep = suggest(strat(), make_data(ramps()), {}, 1e6, today=TODAY_OK)
    assert rep.as_of == CAL[N - 1] and not rep.historical
    assert rep.last_data_date == CAL[N - 1]


# ------------------------------------------------------------------- exits ---

def test_held_stock_below_the_stop_is_a_sell_with_reason_SL():
    paths = ramps()
    paths["H"] = np.concatenate([np.full(9, 100.0), np.full(N - 9, 80.0)])
    rep = suggest(strat(paths), make_data(paths), {"H": hold(100, 100.0)}, 0.0, as_of=CAL[9], today=TODAY_OK)
    r = rows(rep)["H"]
    assert (r.action, r.reason, r.qty) == (SELL, "SL", 100)          # SELL = the full holding
    assert r.ref_price == 80.0 and r.value == pytest.approx(8000.0) and r.pnl_pct == pytest.approx(-20.0)
    assert r.sl_dist_pct == pytest.approx((80 - 85) / 80 * 100)       # already through the stop: negative


def test_trailing_stop_is_a_sell_with_reason_Trail():
    paths = ramps()
    paths["H"] = np.concatenate([np.full(9, 100.0), np.full(N - 9, 118.0)])
    rep = suggest(strat(paths), make_data(paths), {"H": hold(100, 100.0, peak=150.0)}, 0.0, as_of=CAL[9], today=TODAY_OK)
    r = rows(rep)["H"]
    assert (r.action, r.reason) == (SELL, "Trail") and r.trail_level == pytest.approx(120.0)
    assert r.trail_dist_pct < 0


def test_rotation_sells_the_dropped_name_and_buys_the_replacement():
    paths = ramps()
    paths["A"] = np.concatenate([ramp(0.05)[:10], np.full(N - 10, ramp(0.05)[9])])
    held = {"A": hold(10, ramp(0.05)[4], peak=ramp(0.05)[9]), "B": hold(10, ramp(0.04)[4])}
    rep = suggest(strat(paths, n_hold=2, rank_exit=2), make_data(paths), held, 0.0, as_of=CAL[14], today=TODAY_OK)
    r = rows(rep)
    assert (r["A"].action, r["A"].reason, r["A"].rank) == (SELL, "Rotation", 5)
    assert (r["B"].action, r["B"].rank) == (HOLD, 1)
    assert r["C"].action == BUY and r["C"].qty >= 1               # funded by A's sale proceeds
    assert [x.action for x in rep.rows] == [SELL, BUY, HOLD]        # sells first, then buys, then holds


def test_bear_regime_sells_everything_with_reason_Regime_and_no_buys():
    data = make_data(ramps(), index=bear_index())
    s = strat(n_hold=2, rank_exit=2, regime=REGIME)
    rep = suggest(s, data, {"A": hold(10, 100.0), "B": hold(10, 100.0)}, 1_000_000, as_of=CAL[14], today=TODAY_OK)
    assert rep.regime == "BEAR"
    assert {(r.symbol, r.action, r.reason) for r in rep.rows} == {("A", SELL, "Regime"), ("B", SELL, "Regime")}
    assert rep.index_symbol == "IDX" and rep.index_close == 84.0 and rep.index_dma == pytest.approx(89.0) and rep.dma_period == 3
    assert "BEAR" in rep.to_text() and "at/below" in rep.to_text()
    assert not any("slots stay empty" in n for n in rep.notes)       # entries are skipped on purpose


def test_hold_rows_show_stop_and_trail_levels_and_distances():
    data = make_data(ramps())
    px = float(data.closes.at[CAL[9], "A"])
    rep = suggest(strat(), data, {"A": hold(10, 100.0, peak=180.0)}, 500_000, as_of=CAL[9], today=TODAY_OK)
    r = rows(rep)["A"]
    assert r.action == HOLD and r.reason == "Hold" and r.qty == 10
    assert r.sl_level == pytest.approx(85.0) and r.trail_level == pytest.approx(144.0)
    assert r.sl_dist_pct == pytest.approx((px - 85.0) / px * 100) and r.trail_dist_pct == pytest.approx((px - 144.0) / px * 100)
    assert r.pnl_pct == pytest.approx((px / 100 - 1) * 100) and r.peak_price == pytest.approx(180.0)
    text = rep.to_text()
    assert "SLdist%" in text and f"{r.trail_dist_pct:+.1f}" in text


def test_ratcheted_peak_is_used_for_the_trail_level():
    data = make_data(ramps())
    px = float(data.closes.at[CAL[9], "A"])
    r = rows(suggest(strat(), data, {"A": hold(10, 100.0, peak=110.0)}, 0.0, as_of=CAL[9], today=TODAY_OK))["A"]
    assert r.peak_price == pytest.approx(px) and r.trail_level == pytest.approx(px * 0.8) and r.trail_dist_pct == pytest.approx(20.0)


# ---------------------------------------------------------------- warnings ---

def test_stale_data_warning_and_exit_code():
    data = make_data(ramps())
    rep = suggest(strat(), data, {}, 1e6, today=CAL[N - 1] + pd.Timedelta(days=10))
    assert rep.stale and rep.exit_code == 2
    assert any("STALE DATA" in w and "data update" in w for w in rep.warnings)
    fresh = suggest(strat(), data, {}, 1e6, today=TODAY_OK)
    assert not fresh.stale and fresh.warnings == [] and fresh.exit_code == 0


def test_stale_check_uses_the_previous_business_day():
    data = make_data(ramps())                      # last bar Friday 2024-02-09
    assert not suggest(strat(), data, {}, 1e6, today="2024-02-09").stale     # same day
    assert not suggest(strat(), data, {}, 1e6, today="2024-02-12").stale     # Monday: previous business day is Friday
    assert suggest(strat(), data, {}, 1e6, today="2024-02-13").stale         # Tuesday: Monday's close is missing


def test_historical_as_of_is_not_flagged_stale_but_is_labelled():
    rep = suggest(strat(), make_data(ramps()), {}, 1e6, as_of=CAL[9], today=CAL[N - 1] + pd.Timedelta(days=60))
    assert rep.historical and not rep.stale and "HISTORICAL" in rep.label and rep.scheduled


def test_off_schedule_date_is_labelled_preview_and_still_computed():
    rep = suggest(strat(), make_data(ramps()), {}, 1e6, as_of=CAL[8], today=TODAY_OK)   # a Thursday, weekly = Friday
    assert not rep.scheduled and rep.off_schedule and "OFF-SCHEDULE / PREVIEW" in rep.label
    assert any("OFF-SCHEDULE / PREVIEW" in w for w in rep.warnings) and rep.exit_code == 2
    assert [r.symbol for r in rep.rows if r.action == BUY] == ["A", "B", "C"]
    assert "OFF-SCHEDULE / PREVIEW" in rep.to_text() and "OFF-SCHEDULE" in rep.to_html()
    assert rep.next_signal == CAL[9]


def test_next_signal_is_the_following_scheduled_date_and_projects_past_the_calendar():
    data = make_data(ramps())
    assert suggest(strat(), data, {}, 1e6, as_of=CAL[9], today=TODAY_OK).next_signal == CAL[14]
    last = suggest(strat(), data, {}, 1e6, today=TODAY_OK)
    assert last.scheduled and last.next_signal == pd.Timestamp("2024-02-16")


def test_same_close_is_flagged_as_a_parity_setting_and_next_open_is_explained():
    data = make_data(ramps())
    parity = suggest(strat(execution={"fill": "same_close"}), data, {}, 1e6, as_of=CAL[9], today=TODAY_OK)
    assert any("PARITY" in w for w in parity.warnings) and parity.exit_code == 2
    assert "not a real order" in parity.order_note
    live = suggest(strat(), data, {}, 1e6, as_of=CAL[9], today=TODAY_OK)
    assert "NEXT trading day at the open" in live.order_note and live.warnings == []


def test_stale_or_missing_last_price_of_an_involved_symbol_is_flagged():
    paths = ramps()
    h = np.full(N, 100.0)
    h[8:] = np.nan                                  # H stops trading after t=7
    paths["H"] = h
    rep = suggest(strat(paths), make_data(paths), {"H": hold(5, 100.0), "ZZZ": hold(5, 50.0)}, 0.0, as_of=CAL[14], today=TODAY_OK)
    assert any(q.startswith("H: last price is") for q in rep.data_quality)
    assert any(q.startswith("ZZZ:") and "no price data" in q for q in rep.data_quality)
    assert rep.exit_code == 2 and any("data-quality flag" in w for w in rep.warnings)
    assert "DATA QUALITY" in rep.to_text()


def test_as_of_after_the_data_or_on_a_non_trading_day_is_an_error():
    data = make_data(ramps())
    with pytest.raises(SuggestError, match="after the last stored"):
        suggest(strat(), data, {}, 1e6, as_of=CAL[N - 1] + pd.Timedelta(days=7))
    with pytest.raises(SuggestError, match="not a trading day"):
        suggest(strat(), data, {}, 1e6, as_of=CAL[9] + pd.Timedelta(days=1))   # Saturday


def test_no_data_is_an_error_not_a_crash():
    with pytest.raises(SuggestError, match="data update"):
        suggest(strat(), PriceFrames(closes=pd.DataFrame()), {}, 1e6)


# ------------------------------------------------------------------- costs ---

def test_zero_costs_are_stated_and_estimated_costs_are_zero():
    rep = suggest(strat(), make_data(ramps()), {}, 1e6, as_of=CAL[9], today=TODAY_OK)
    assert rep.zero_costs and rep.est_costs == 0.0
    assert "zero" in rep.to_text().lower() and "Estimated costs: 0" in rep.to_text()


def test_costs_reduce_buy_quantities_and_are_estimated():
    data = make_data(ramps())
    plain = suggest(strat(), data, {}, 1_000_000, as_of=CAL[9], today=TODAY_OK)
    costly = suggest(strat().with_overrides({"costs.brokerage_pct": 0.01, "costs.slippage_pct": 0.005}), data, {},
                     1_000_000, as_of=CAL[9], today=TODAY_OK)
    assert not costly.zero_costs and costly.est_costs > 0
    for sym in "ABC":
        px = float(data.closes.at[CAL[9], sym])
        assert rows(costly)[sym].qty == math.floor(1_000_000 / 3 / (px * 1.005 * 1.01))
        assert rows(costly)[sym].qty <= rows(plain)[sym].qty
    assert any("re-sized" in n for n in costly.notes)
    assert costly.est_costs == pytest.approx(sum(r.est_cost for r in costly.rows))


# ----------------------------------------------------------------- outputs ---

def test_html_escapes_injected_strings():
    evil = "<script>alert(1)</script>"
    data = make_data(ramps())
    rep = suggest(strat(), data, {evil: hold(5, 50.0)}, 1e6, as_of=CAL[9], today=TODAY_OK)
    rep.warnings.append("<img src=x onerror=alert(2)>")
    rep.data_quality.append("<b>bad</b>")
    rep.notes.append("<i>note</i>")
    html_text = rep.to_html()
    assert "<script" not in html_text.lower() and "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "<img" not in html_text and "&lt;img" in html_text
    assert "<b>bad</b>" not in html_text and "<i>note</i>" not in html_text
    assert "<link" not in html_text and "http" not in html_text


def test_html_is_self_contained_and_lists_the_rows():
    rep = suggest(strat(), make_data(ramps()), {"A": hold(10, 100.0)}, 500_000, as_of=CAL[9], today=TODAY_OK)
    h = rep.to_html()
    assert h.startswith("<!DOCTYPE html>") and "<style>" in h and "<link" not in h and "<script" not in h
    for sym in ("A", "B", "C"):
        assert f"<td>{sym}</td>" in h
    assert "BUY" in h and "HOLD" in h


def test_alert_text_shape():
    data = make_data(ramps(), index=bear_index())
    rep = suggest(strat(regime=REGIME), data, {}, 1_000_000, today=TODAY_OK)     # last day = a scheduled Friday
    lines = rep.to_alert_text().splitlines()
    assert lines[0] == "synthetic 2024-02-09: 3 BUY, 0 SELL, 0 HOLD"
    assert lines[1].startswith("Regime: BULL | Portfolio 1,000,000 | Cash 1,000,000")
    assert [l.split()[0:2] for l in lines[2:5]] == [["BUY", "A"], ["BUY", "B"], ["BUY", "C"]]
    assert lines[2].startswith("BUY A x") and "(New entry)" in lines[2]
    assert any(l.startswith("Orders:") for l in lines) and lines[-1] == f"Next signal: {rep.next_signal:%Y-%m-%d}"
    assert len(rep.to_alert_text()) < 1500
    hist = suggest(strat(regime=REGIME), data, {}, 1_000_000, as_of=CAL[9], today=TODAY_OK).to_alert_text().splitlines()
    assert hist[1] == "[HISTORICAL AS-OF]"


def test_alert_text_truncates_long_lists_and_mentions_warnings_and_report(tmp_path):
    paths = {f"S{i:02d}": ramp(0.05 - i * 0.001) for i in range(12)}
    s = strat(paths, n_hold=10)
    rep = suggest(s, make_data(paths), {}, 5_000_000, as_of=CAL[8], today=TODAY_OK)     # off-schedule -> warning
    rep.save(tmp_path)
    text = rep.to_alert_text(max_lines=3)
    assert "... and 7 more" in text and "1 warning(s): OFF-SCHEDULE" in text
    assert f"Report: runs/{rep.report_dir.name}/suggestion.html" in text
    assert "[OFF-SCHEDULE / PREVIEW | HISTORICAL AS-OF]" in text


def test_no_trades_alert_says_hold_everything():
    data = make_data(ramps())
    held = {"A": hold(10, 100.0), "B": hold(10, 100.0), "C": hold(10, 100.0)}
    rep = suggest(strat(), data, held, 0.0, as_of=CAL[9], today=TODAY_OK)
    assert rep.counts() == {BUY: 0, SELL: 0, HOLD: 3} and "No trades: hold everything." in rep.to_alert_text()


def test_save_writes_the_four_files_and_never_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("SMTP_PASSWORD", "hunter2-secret")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456789:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")
    rep = suggest(strat(), make_data(ramps()), {"A": hold(10, 100.0)}, 500_000, as_of=CAL[9], today=TODAY_OK)
    out = rep.save(tmp_path)
    assert out.parent == tmp_path and out.name.startswith("suggest_synthetic_2024-01-12_")
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "suggestion.html", "suggestion.txt", "suggestions.csv"]
    frame = pd.read_csv(out / "suggestions.csv")
    assert list(frame.columns)[:6] == ["symbol", "action", "reason", "rank", "ref_price", "qty"]
    assert set(frame["action"]) == {"BUY", "HOLD"}
    meta = json.loads((out / "meta.json").read_text())
    assert meta["strategy"] == "synthetic" and meta["signal_date"] == "2024-01-12" and meta["counts"]["BUY"] >= 1
    assert meta["scheduled"] is True and meta["exit_code"] == 0
    blob = "".join(p.read_text() for p in out.iterdir())
    assert "hunter2-secret" not in blob and "AAAAAAAAAAAA" not in blob and str(tmp_path) not in blob
    assert f"Saved to runs/{out.name}/" in rep.to_text()
    again = rep.save(tmp_path)
    assert again != out and again.exists()                          # never overwritten


def test_text_report_has_the_expected_sections():
    data = make_data(ramps(), index=bear_index())
    t = suggest(strat(regime=REGIME), data, {"A": hold(10, 100.0)}, 500_000, as_of=CAL[9], today=TODAY_OK).to_text()
    for part in ("SUGGESTIONS  synthetic  signal date 2024-01-12", "Regime: BULL", "IDX 109.00 is above its 3-DMA",
                 "Cash 500,000", "Portfolio", "Actions:", "Action ", "Estimated costs", "NEXT trading day at the open"):
        assert part in t, part


# ------------------------------------------------------ suggest equivalence ---

def _trade_key(items):
    return sorted(items)


def _suggest_key(rep):
    return _trade_key((r.symbol, r.action, "Entry" if r.reason == "New entry" else r.reason, r.qty) for r in rep.rows)


def _decision_key(ev):
    return _trade_key((t.symbol, t.action, t.reason, t.qty) for t in ev.trades)


def _equivalence(strategy, data):
    res = run_backtest(strategy, data, keep_decisions=True)
    assert res.decisions
    saw = set()
    for d in res.decisions:
        rep = suggest(strategy, data, d.holdings_before, d.cash_before, as_of=d.signal_date, today=TODAY_OK)
        assert _suggest_key(rep) == _decision_key(d.evaluation), \
            f"suggest differs from the backtest decision on {d.signal_date.date()}"
        want_rank = {t.symbol: (t.rank, t.ref_price) for t in d.evaluation.trades}
        assert {r.symbol: (r.rank, r.ref_price) for r in rep.rows} == want_rank
        assert rep.regime == d.evaluation.regime
        saw.update(r.action for r in rep.rows)
    return res, saw


def test_suggest_equals_the_backtest_decision_on_every_signal_date_same_close():
    paths = ramps()
    paths["A"] = np.concatenate([ramp(0.05)[:14], np.full(N - 14, ramp(0.05)[13] * 0.7)])      # A crashes -> SL / rotation
    paths["B"] = np.concatenate([ramp(0.04)[:19], np.full(N - 19, ramp(0.04)[18])])           # B stalls -> rotation
    s = make_strategy(list(paths), n_hold=3, rank_exit=3)                                      # fill: same_close
    res, saw = _equivalence(s, make_data(paths))
    assert {BUY, SELL, HOLD} <= saw, "the scenario must exercise buys, sells and holds"
    assert len(res.trades) >= 2


def test_suggest_equals_the_backtest_decision_with_a_regime_and_next_open_fills():
    paths = ramps()
    data = make_data(paths, index=bear_index(), open_factor=0.99)
    s = make_strategy(list(paths), n_hold=3, regime=REGIME, execution={"fill": "next_open"})
    res, saw = _equivalence(s, data)
    regimes = {d.evaluation.regime for d in res.decisions}
    assert regimes == {"BULL", "BEAR"} and (res.trades["exit_reason"] == "Regime").any()
    assert {BUY, SELL} <= saw


def test_suggest_equals_the_backtest_when_the_snapshot_holdings_come_back_through_the_holdings_files(tmp_path):
    from core import holdings as hld

    paths = ramps()
    paths["A"] = np.concatenate([ramp(0.05)[:14], np.full(N - 14, ramp(0.05)[13] * 0.7)])
    s = make_strategy(list(paths), n_hold=3, rank_exit=3)
    data = make_data(paths)
    res = run_backtest(s, data, keep_decisions=True)
    for i, d in enumerate(res.decisions):
        p = tmp_path / f"h{i}.csv"
        hld.save_holdings(p, d.holdings_before)
        hld.save_cash(p, d.cash_before)
        rep = suggest(s, data, hld.load_holdings(p), hld.load_cash(p), as_of=d.signal_date, today=TODAY_OK)
        assert _suggest_key(rep) == _decision_key(d.evaluation)
