"""record_trades: applying real fills to holdings + cash, validation, idempotency, journal, backups."""

from datetime import datetime

import pandas as pd
import pytest

from core import holdings as hld
from core import record
from core.engine import Holding
from core.record import AlreadyRecorded, Fill, RecordError, record_trades

D1 = pd.Timestamp("2024-02-12")
D2 = pd.Timestamp("2024-02-13")


def fill(sym, side, qty, price, date=D1, fees=0.0):
    return Fill(sym, side, qty, price, date, fees)


def setup(tmp_path, positions=None, cash=100_000.0, name="strat.csv"):
    p = tmp_path / "holdings" / name
    hld.save_holdings(p, positions or {})
    hld.save_cash(p, cash)
    return p


def held(qty=10, entry=100.0, date="2024-01-05", peak=120.0):
    return Holding(qty, entry, pd.Timestamp(date), peak)


def snapshot(p):
    return (p.read_text(), hld.cash_path(p).read_text())


# ------------------------------------------------------------- applying ---

def test_buy_opens_a_position_and_subtracts_cash_and_fees(tmp_path):
    p = setup(tmp_path)
    res = record_trades("strat", [fill("AAA", "BUY", 10, 50.0, fees=5.0)], p)
    h = hld.load_holdings(p)["AAA"]
    assert (h.qty, h.entry_price, h.entry_date, h.peak_price) == (10, 50.0, D1, 50.0)
    assert hld.load_cash(p) == pytest.approx(100_000 - 505.0)
    assert res.cash_before == 100_000 and res.cash_after == pytest.approx(99_495.0)
    assert not res.warnings


def test_sell_adds_proceeds_minus_fees_and_removes_the_position(tmp_path):
    p = setup(tmp_path, {"AAA": held(10)}, cash=1000.0)
    record_trades("strat", [fill("AAA", "SELL", 10, 130.0, fees=7.5)], p)
    assert hld.load_holdings(p) == {}
    assert hld.load_cash(p) == pytest.approx(1000 + 1300 - 7.5)


def test_partial_sell_keeps_entry_price_date_and_peak(tmp_path):
    p = setup(tmp_path, {"AAA": held(10, 100.0, "2024-01-05", 140.0)})
    record_trades("strat", [fill("AAA", "SELL", 4, 120.0)], p)
    h = hld.load_holdings(p)["AAA"]
    assert (h.qty, h.entry_price, h.entry_date, h.peak_price) == (6, 100.0, pd.Timestamp("2024-01-05"), 140.0)


def test_top_up_averages_the_entry_price_with_a_warning(tmp_path):
    p = setup(tmp_path, {"AAA": held(10, 100.0, "2024-01-05", 110.0)})
    res = record_trades("strat", [fill("AAA", "BUY", 10, 120.0)], p)
    h = hld.load_holdings(p)["AAA"]
    assert h.qty == 20 and h.entry_price == pytest.approx(110.0)
    assert h.entry_date == pd.Timestamp("2024-01-05") and h.peak_price == pytest.approx(120.0)
    assert any("top-up" in w for w in res.warnings)


def test_sells_are_applied_before_buys_on_the_same_date(tmp_path):
    # cash alone cannot pay for the buy; the sale proceeds make it possible
    p = setup(tmp_path, {"OLD": held(10, 100.0)}, cash=100.0)
    record_trades("strat", [fill("NEW", "BUY", 10, 100.0), fill("OLD", "SELL", 10, 100.0)], p)
    pos = hld.load_holdings(p)
    assert set(pos) == {"NEW"} and hld.load_cash(p) == pytest.approx(100.0)


def test_notes_survive_for_remaining_symbols(tmp_path):
    p = setup(tmp_path)
    hld.save_holdings(p, {"AAA": held(10), "BBB": held(5)}, notes={"AAA": "keep me", "BBB": "gone"})
    record_trades("strat", [fill("BBB", "SELL", 5, 100.0)], p)
    _, notes = hld.read_holdings(p)
    assert notes == {"AAA": "keep me"}


def test_peak_ratchet_from_closes_only_when_asked(tmp_path):
    idx = pd.bdate_range("2024-01-02", periods=40)
    closes = pd.DataFrame({"AAA": [100.0 + i for i in range(40)]}, index=idx)
    p = setup(tmp_path, {"AAA": held(10, 100.0, "2024-01-05", 100.0)})
    record_trades("strat", [fill("AAA", "SELL", 1, 100.0)], p)
    assert hld.load_holdings(p)["AAA"].peak_price == 100.0
    record_trades("strat", [fill("AAA", "SELL", 1, 100.0, date=D2)], p, closes=closes, peak_as_of=idx[20])
    expected = float(closes["AAA"].loc[pd.Timestamp("2024-01-05"):idx[20]].max())
    assert hld.load_holdings(p)["AAA"].peak_price == pytest.approx(expected)


# ----------------------------------------------------------- validation ---

@pytest.mark.parametrize("fills, needle", [
    ([fill("AAA", "SELL", 11, 100.0)], "only 10 held"),
    ([fill("ZZZ", "SELL", 1, 100.0)], "not held"),
    ([fill("NEW", "BUY", 1000, 1000.0)], "cash is"),
])
def test_refusals_write_nothing(tmp_path, fills, needle):
    p = setup(tmp_path, {"AAA": held(10)}, cash=500.0)
    before = snapshot(p)
    with pytest.raises(RecordError) as ei:
        record_trades("strat", fills, p)
    assert needle in str(ei.value)
    assert snapshot(p) == before
    assert not hld.journal_path(p).exists()
    assert not hld.backup_dir(p).exists()


def test_all_problems_are_listed_together(tmp_path):
    p = setup(tmp_path, {"AAA": held(10)}, cash=10.0)
    with pytest.raises(RecordError) as ei:
        record_trades("strat", [fill("AAA", "SELL", 99, 1.0), fill("ZZZ", "SELL", 1, 1.0), fill("N", "BUY", 5, 100.0)], p)
    assert len(ei.value.errors) == 3


def test_force_clamps_oversell_skips_unknown_and_clamps_cash(tmp_path):
    p = setup(tmp_path, {"AAA": held(10)}, cash=500.0)
    res = record_trades("strat", [fill("AAA", "SELL", 15, 100.0), fill("ZZZ", "SELL", 1, 100.0),
                                  fill("NEW", "BUY", 100, 100.0)], p, force=True)
    pos = hld.load_holdings(p)
    assert "AAA" not in pos and pos["NEW"].qty == 100
    assert hld.load_cash(p) == 0.0
    assert any("ZZZ" in s for s in res.skipped) and len(res.warnings) >= 2
    j = record.read_journal(p)
    assert set(j["symbol"]) == {"AAA", "NEW"}                  # skipped fill is not journaled
    assert j.loc[j["symbol"] == "AAA", "quantity"].iloc[0] == "10"   # clamped quantity is what is journaled


def test_missing_holdings_or_cash_file_is_an_error(tmp_path):
    with pytest.raises(RecordError, match="holdings init"):
        record_trades("strat", [fill("A", "BUY", 1, 1.0)], tmp_path / "nope.csv")
    p = tmp_path / "h.csv"
    hld.save_holdings(p, {})
    with pytest.raises(RecordError, match="cash file"):
        record_trades("strat", [fill("A", "BUY", 1, 1.0)], p)


# ---------------------------------------------------------------- parsing ---

def test_parse_fills_accepts_aliases_blank_rows_and_default_fees():
    fills = record.parse_fills("\ufeffSymbol,Action,Qty,Px,Date\nabc,buy,\"1,000\",10.5,2024-02-12\n,,,,\n")
    assert fills == [Fill("abc", "BUY", 1000, 10.5, D1, 0.0)]


@pytest.mark.parametrize("row", [
    "A,HOLD,1,10,2024-02-12,0", "A,BUY,0,10,2024-02-12,0", "A,BUY,1.5,10,2024-02-12,0",
    "A,BUY,1,-1,2024-02-12,0", "A,BUY,1,10,not-a-date,0", "A,BUY,1,10,2024-02-12,-1",
    "A,BUY,1,abc,2024-02-12,0", ",BUY,1,10,2024-02-12,0", "A,BUY,1,nan,2024-02-12,0",
])
def test_parse_fills_rejects_bad_rows(row):
    with pytest.raises(RecordError):
        record.parse_fills("symbol,side,quantity,price,date,fees\n" + row + "\n")


def test_parse_fills_rejects_missing_columns_and_empty_files():
    with pytest.raises(RecordError, match="missing column"):
        record.parse_fills("symbol,side,quantity\nA,BUY,1\n")
    with pytest.raises(RecordError):
        record.parse_fills("")
    with pytest.raises(RecordError, match="no rows"):
        record.parse_fills("symbol,side,quantity,price,date\n")


def test_load_fills_returns_the_file_hash_and_missing_file_raises(tmp_path):
    f = tmp_path / "fills.csv"
    f.write_text("symbol,side,quantity,price,date,fees\nAAA,BUY,2,10,2024-02-12,1\n")
    fills, digest = record.load_fills(f)
    assert fills[0].fees == 1.0 and len(digest) == 64
    f2 = tmp_path / "fills2.csv"
    f2.write_bytes(f.read_bytes())
    assert record.load_fills(f2)[1] == digest
    with pytest.raises(FileNotFoundError):
        record.load_fills(tmp_path / "missing.csv")


# ------------------------------------------------- idempotency + journal ---

def _fills_file(tmp_path):
    f = tmp_path / "fills.csv"
    f.write_text("symbol,side,quantity,price,date,fees\nAAA,BUY,10,50,2024-02-12,5\n")
    return f


def test_same_fills_file_cannot_be_recorded_twice_unless_forced(tmp_path):
    p = setup(tmp_path)
    fills, digest = record.load_fills(_fills_file(tmp_path))
    record_trades("strat", fills, p, source="fills.csv", source_hash=digest)
    after_first = snapshot(p)
    with pytest.raises(AlreadyRecorded):
        record_trades("strat", fills, p, source="fills.csv", source_hash=digest)
    assert snapshot(p) == after_first
    assert len(record.read_journal(p)) == 1
    record_trades("strat", fills, p, source="fills.csv", source_hash=digest, force=True)
    assert hld.load_holdings(p)["AAA"].qty == 20
    assert len(record.read_journal(p)) == 2


def test_idempotency_without_an_explicit_hash_uses_the_fill_content(tmp_path):
    p = setup(tmp_path)
    fills = [fill("AAA", "BUY", 1, 10.0)]
    record_trades("strat", fills, p)
    with pytest.raises(AlreadyRecorded):
        record_trades("strat", [fill("AAA", "BUY", 1, 10.0)], p)


def test_journal_is_append_only_with_header_and_running_cash(tmp_path):
    p = setup(tmp_path, cash=10_000.0)
    stamp = datetime(2024, 2, 12, 16, 0, 0)
    record_trades("strat", [fill("AAA", "BUY", 10, 100.0, fees=2.0)], p, source="a", now=stamp)
    first = hld.journal_path(p).read_text()
    record_trades("strat", [fill("BBB", "BUY", 5, 100.0, date=D2)], p, source="b", now=stamp)
    text = hld.journal_path(p).read_text()
    assert text.startswith(first)                                  # earlier lines untouched
    lines = text.strip().splitlines()
    assert lines[0] == ",".join(record.JOURNAL_COLUMNS) and len(lines) == 3
    j = record.read_journal(p)
    assert list(j["symbol"]) == ["AAA", "BBB"] and list(j["side"]) == ["BUY", "BUY"]
    assert float(j["cash_after"].iloc[0]) == pytest.approx(10_000 - 1002)
    assert float(j["cash_after"].iloc[1]) == pytest.approx(10_000 - 1002 - 500)
    assert j["recorded_at"].iloc[0] == "2024-02-12 16:00:00" and j["strategy"].iloc[0] == "strat"


def test_backup_of_the_old_holdings_and_cash_is_created(tmp_path):
    p = setup(tmp_path, {"AAA": held(10)}, cash=777.0)
    old = snapshot(p)
    res = record_trades("strat", [fill("AAA", "SELL", 10, 100.0)], p)
    assert len(res.backups) == 2
    baks = {b.name.split(".")[0]: b for b in res.backups}
    assert {b.parent.name for b in res.backups} == {"backups"}
    contents = sorted(b.read_text() for b in res.backups)
    assert contents == sorted(old)


def test_dry_run_writes_nothing(tmp_path):
    p = setup(tmp_path, {"AAA": held(10)})
    before = snapshot(p)
    res = record_trades("strat", [fill("AAA", "SELL", 10, 100.0)], p, dry_run=True)
    assert res.dry_run and "DRY RUN" in res.text()
    assert res.positions == {} and res.cash_after == pytest.approx(101_000.0)
    assert snapshot(p) == before
    assert not hld.journal_path(p).exists() and not hld.backup_dir(p).exists()
    # and a dry run does not trigger the idempotency guard for the real run
    record_trades("strat", [fill("AAA", "SELL", 10, 100.0)], p)


def test_no_secret_like_values_are_needed_or_stored(tmp_path, monkeypatch):
    monkeypatch.setenv("SMTP_PASSWORD", "hunter2-secret")
    p = setup(tmp_path)
    record_trades("strat", [fill("AAA", "BUY", 1, 10.0)], p)
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert "hunter2-secret" not in f.read_text()


# --------------------------------------------------- suggestion folder ---

def _suggestion_dir(tmp_path):
    d = tmp_path / "suggest_x"
    d.mkdir()
    pd.DataFrame([
        {"symbol": "AAA", "action": "BUY", "reason": "New entry", "rank": 1, "ref_price": 100.0, "qty": 10},
        {"symbol": "BBB", "action": "SELL", "reason": "SL", "rank": 2, "ref_price": 50.0, "qty": 4},
        {"symbol": "CCC", "action": "HOLD", "reason": "Hold", "rank": 3, "ref_price": 70.0, "qty": 5},
        {"symbol": "DDD", "action": "BUY", "reason": "New entry", "rank": 4, "ref_price": 10.0, "qty": float("nan")},
    ]).to_csv(d / "suggestions.csv", index=False)
    return d


def test_fills_from_suggestion_uses_override_prices_then_reference_price(tmp_path):
    d = _suggestion_dir(tmp_path)
    prices = tmp_path / "prices.csv"
    prices.write_text("symbol,price\nAAA,101.5\n")
    fills, digest, warns = record.fills_from_suggestion(d, "2024-02-12", prices)
    by = {f.symbol: f for f in fills}
    assert set(by) == {"AAA", "BBB"}                        # HOLD and quantity-less rows are not applied
    assert by["AAA"].price == 101.5 and by["AAA"].quantity == 10 and by["AAA"].date == D1
    assert by["BBB"].price == 50.0 and by["BBB"].side == "SELL"
    assert any("BBB" in w and "reference price" in w for w in warns)
    assert any("DDD" in w for w in warns)
    # hash depends on the fill date and on the price file
    assert record.fills_from_suggestion(d, "2024-02-13", prices)[1] != digest
    assert record.fills_from_suggestion(d, "2024-02-12")[1] != digest
    assert record.fills_from_suggestion(d, "2024-02-12", prices)[1] == digest


def test_accepting_a_suggestion_applies_it_once(tmp_path):
    d = _suggestion_dir(tmp_path)
    p = setup(tmp_path, {"BBB": held(4, 60.0)}, cash=5000.0)
    fills, digest, warns = record.fills_from_suggestion(d, "2024-02-12")
    res = record_trades("strat", fills, p, source="suggest_x", source_hash=digest, extra_warnings=warns)
    assert set(hld.load_holdings(p)) == {"AAA"}
    assert hld.load_cash(p) == pytest.approx(5000 - 1000 + 200)
    assert any("reference price" in w for w in res.warnings)
    with pytest.raises(AlreadyRecorded):
        record_trades("strat", fills, p, source="suggest_x", source_hash=digest)


def test_fills_from_suggestion_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        record.fills_from_suggestion(tmp_path, "2024-02-12")
    d = _suggestion_dir(tmp_path)
    with pytest.raises(FileNotFoundError):
        record.fills_from_suggestion(d, "2024-02-12", tmp_path / "nope.csv")
    bad = tmp_path / "bad.csv"
    bad.write_text("sym,px\nAAA,1\n")
    with pytest.raises(RecordError, match="symbol, price"):
        record.fills_from_suggestion(d, "2024-02-12", bad)
    only_hold = tmp_path / "only_hold"
    only_hold.mkdir()
    pd.DataFrame([{"symbol": "C", "action": "HOLD", "reason": "Hold", "rank": 1, "ref_price": 1.0, "qty": 1}]
                 ).to_csv(only_hold / "suggestions.csv", index=False)
    with pytest.raises(RecordError, match="no BUY or SELL"):
        record.fills_from_suggestion(only_hold, "2024-02-12")
