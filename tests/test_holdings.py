"""Holdings + cash files: format, validation, atomic write, backups (all in tmp dirs)."""

import json
import os

import pandas as pd
import pytest

from core import engine, paths
from core import holdings as hld
from core.engine import Holding
from core.holdings import HoldingsError
from tests.synth import make_strategy

HEADER = "symbol,quantity,entry_price,entry_date,peak_price,notes\n"


def pos(qty=10, entry=100.0, date="2024-01-05", peak=None):
    return Holding(qty, entry, pd.Timestamp(date), peak if peak is not None else entry)


def same(a, b):
    """Holding equality that treats the NaN ``entry_score`` as equal."""
    return (a.qty, a.entry_price, a.entry_date, a.peak_price) == (b.qty, b.entry_price, b.entry_date, b.peak_price)


def write(tmp_path, body, header=HEADER, name="s.csv"):
    p = tmp_path / name
    p.write_text(header + body, encoding="utf-8")
    return p


# ------------------------------------------------------------ round trip ---

def test_round_trip_keeps_values_notes_and_sorts_symbols(tmp_path):
    p = tmp_path / "s.csv"
    hld.save_holdings(p, {"ZED": pos(5, 12.5, "2024-02-01", 15.25), "ABC": pos(10, 100.0)}, notes={"ABC": "core, long"})
    text = p.read_text()
    assert text.splitlines()[0] == "symbol,quantity,entry_price,entry_date,peak_price,notes"
    assert [line.split(",")[0] for line in text.splitlines()[1:]] == ["ABC", "ZED"]
    loaded, notes = hld.read_holdings(p)
    assert same(loaded["ZED"], Holding(5, 12.5, pd.Timestamp("2024-02-01"), 15.25))
    assert loaded["ABC"].qty == 10 and notes == {"ABC": "core, long"}


def test_load_returns_the_engine_structure(tmp_path):
    p = tmp_path / "s.csv"
    hld.save_holdings(p, {"A": pos()})
    loaded = hld.load_holdings(p)
    assert isinstance(loaded["A"], Holding)
    assert engine.to_holding(loaded["A"]) is loaded["A"]
    assert hld.to_engine_holdings({"A": {"qty": 3, "entry_price": 5, "entry_date": "2024-01-02", "peak_price": 6}})["A"].qty == 3
    back = hld.from_engine_holdings(loaded)
    assert set(back) == set(loaded) and same(back["A"], loaded["A"])


def test_column_aliases_blank_rows_and_bom_are_accepted(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("\ufeffSymbol,Qty,Entry_Price,Date,Peak\nAAA,3,10,2024-01-02,12\n,,,,\n", encoding="utf-8")
    assert hld.load_holdings(p)["AAA"].peak_price == 12.0


def test_empty_holdings_file_is_valid(tmp_path):
    p = tmp_path / "s.csv"
    hld.save_holdings(p, {})
    assert hld.load_holdings(p) == {}


def test_default_path_comes_from_core_paths():
    assert hld.default_path("x") == paths.holdings_file("x")
    assert hld.cash_path(hld.default_path("x")).name == "x_cash.json"
    assert hld.journal_path(hld.default_path("x")).name == "x_journal.csv"


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        hld.load_holdings(tmp_path / "nope.csv")


# ------------------------------------------------------------ validation ---

@pytest.mark.parametrize("body,fragment", [
    ("A,10,100,2024-01-05,100,\nA,5,100,2024-01-05,100,\n", "duplicate symbol"),
    ("A,0,100,2024-01-05,100,\n", "quantity"),
    ("A,-5,100,2024-01-05,100,\n", "quantity"),
    ("A,1.5,100,2024-01-05,100,\n", "quantity"),
    ("A,10,0,2024-01-05,100,\n", "entry_price"),
    ("A,10,-3,2024-01-05,100,\n", "entry_price"),
    ("A,10,100,2024-01-05,0,\n", "peak_price"),
    ("A,10,abc,2024-01-05,100,\n", "not a number"),
    ("A,10,100,2024-13-45,100,\n", "date"),
    ("A,10,100,garbage,100,\n", "date"),
    ("A,10,100,2024-01-05,90,\n", "below entry_price"),
    (",10,100,2024-01-05,100,\n", "empty symbol"),
])
def test_invalid_rows_are_rejected_with_a_clear_message(tmp_path, body, fragment):
    with pytest.raises(HoldingsError, match=fragment):
        hld.load_holdings(write(tmp_path, body))


def test_missing_required_column_and_empty_file(tmp_path):
    with pytest.raises(HoldingsError, match="missing column"):
        hld.load_holdings(write(tmp_path, "A,10,100\n", header="symbol,quantity,entry_price\n"))
    p = tmp_path / "empty.csv"
    p.write_text("")
    with pytest.raises(HoldingsError, match="empty"):
        hld.load_holdings(p)


def test_save_validates_before_touching_the_disk(tmp_path):
    p = tmp_path / "s.csv"
    hld.save_holdings(p, {"A": pos()})
    before = p.read_text()
    with pytest.raises(HoldingsError):
        hld.save_holdings(p, {"A": Holding(0, 100.0, pd.Timestamp("2024-01-05"), 100.0)})
    with pytest.raises(HoldingsError):
        hld.save_holdings(p, {"A": Holding(5, 100.0, pd.Timestamp("2024-01-05"), 50.0)})
    assert p.read_text() == before
    assert not (tmp_path / "backups").exists()


# ----------------------------------------------------- atomic write + backup ---

def test_atomic_write_leaves_the_old_file_and_no_temp_file_when_the_rename_fails(tmp_path, monkeypatch):
    p = tmp_path / "s.csv"
    hld.save_holdings(p, {"A": pos()})
    before = p.read_text()

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(hld.os, "replace", boom)
    with pytest.raises(OSError):
        hld.save_holdings(p, {"B": pos()})
    monkeypatch.undo()
    assert p.read_text() == before
    assert [f.name for f in tmp_path.iterdir() if f.name.endswith(".tmp")] == []


def test_write_goes_through_a_temp_file_in_the_same_folder(tmp_path, monkeypatch):
    seen = []
    real = os.replace

    def spy(src, dst):
        seen.append((os.path.dirname(src), os.path.basename(src), os.path.basename(dst)))
        real(src, dst)

    monkeypatch.setattr(hld.os, "replace", spy)
    hld.save_holdings(tmp_path / "s.csv", {})
    assert seen and seen[0][0] == str(tmp_path) and seen[0][1].endswith(".tmp") and seen[0][2] == "s.csv"


def test_backup_copy_is_made_before_each_update_but_not_for_the_first_write(tmp_path):
    p = tmp_path / "s.csv"
    assert hld.save_holdings(p, {"A": pos(1)}) is None
    old = p.read_text()
    bak = hld.save_holdings(p, {"B": pos(2)})
    assert bak is not None and bak.parent == tmp_path / "backups" and bak.read_text() == old
    bak2 = hld.save_holdings(p, {"C": pos(3)})
    assert bak2 != bak and len(list((tmp_path / "backups").glob("s.csv.*.bak"))) == 2


# ------------------------------------------------------------------- cash ---

def test_cash_sidecar_round_trip_and_backup(tmp_path):
    p = tmp_path / "s.csv"
    assert hld.load_cash(p) is None
    hld.save_cash(p, 123456.789)
    assert hld.load_cash(p) == pytest.approx(123456.79)
    data = json.loads(hld.cash_path(p).read_text())
    assert set(data) == {"cash", "currency", "updated_at"} and data["currency"] == "INR"
    bak = hld.save_cash(p, 5.0)
    assert bak is not None and json.loads(bak.read_text())["cash"] == pytest.approx(123456.79)
    assert hld.load_cash(p) == 5.0


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "abc", None])
def test_invalid_cash_is_rejected(tmp_path, bad):
    with pytest.raises(HoldingsError):
        hld.save_cash(tmp_path / "s.csv", bad)


def test_corrupt_cash_file_is_reported(tmp_path):
    p = tmp_path / "s.csv"
    hld.cash_path(p).write_text("{not json")
    with pytest.raises(HoldingsError, match="cash"):
        hld.load_cash(p)
    hld.cash_path(p).write_text(json.dumps({"cash": -5}))
    with pytest.raises(HoldingsError):
        hld.load_cash(p)


# ------------------------------------------------------------------- init ---

def test_init_creates_empty_holdings_with_the_strategy_capital_and_refuses_overwrite(tmp_path):
    strat = make_strategy(["A"], n_hold=3)
    p = tmp_path / "synthetic.csv"
    assert hld.init_holdings(strat, p) == p
    assert hld.load_holdings(p) == {} and hld.load_cash(p) == strat.capital.initial_capital
    with pytest.raises(HoldingsError, match="already exists"):
        hld.init_holdings(strat, p)
    hld.init_holdings(strat, p, cash=5000, force=True)
    assert hld.load_cash(p) == 5000.0
    assert list((tmp_path / "backups").glob("synthetic_cash.json.*.bak"))


def test_init_default_location_uses_core_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "holdings_dir", lambda: tmp_path)
    strat = make_strategy(["A"], n_hold=3)
    target = hld.init_holdings(strat)
    assert target == tmp_path / "synthetic.csv" and target.exists()


def test_summary_text_lists_positions_and_cash():
    text = hld.holdings_summary({"ABC": pos(10, 100.0)}, 2500.0)
    assert "ABC" in text and "1,000.00" in text and "Cash: 2,500.00" in text
    assert "No open positions" in hld.holdings_summary({}, None) and "not set" in hld.holdings_summary({}, None)
