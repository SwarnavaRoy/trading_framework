import pandas as pd
import pytest

from core.data.store import PRICE_COLUMNS, PriceStore, get_prices
from tests.helpers import make_frame


def test_write_read_round_trip(tmp_path):
    store = PriceStore(tmp_path)
    frame = make_frame(periods=10)
    assert store.write("AAA", frame, source="fake") == 10
    out = store.read("AAA")
    assert list(out.columns) == PRICE_COLUMNS
    assert out.index.is_monotonic_increasing and out.index.is_unique
    pd.testing.assert_frame_equal(out, frame, check_freq=False)
    assert (tmp_path / "prices" / "AAA.parquet").exists()
    assert (tmp_path / "metadata.json").exists()


def test_raw_and_adjusted_close_both_kept(tmp_path):
    store = PriceStore(tmp_path)
    frame = make_frame(periods=5)
    store.write("AAA", frame)
    out = store.read("AAA")
    assert (out["close"] != out["adj_close"]).all()


def test_append_only_adds_new_dates_and_dedupes(tmp_path):
    store = PriceStore(tmp_path)
    full = make_frame(periods=20)
    store.write("AAA", full.iloc[:10])
    # overlap of 3 days + 10 new
    added = store.append("AAA", full.iloc[7:])
    assert added == 10
    out = store.read("AAA")
    assert len(out) == 20
    assert out.index.is_unique and out.index.is_monotonic_increasing
    # appending the same thing again adds nothing
    assert store.append("AAA", full) == 0
    assert store.last_date("AAA") == full.index.max()


def test_append_replaces_overlapping_revision(tmp_path):
    store = PriceStore(tmp_path)
    full = make_frame(periods=10)
    store.write("AAA", full)
    revised = full.iloc[[-1]].copy()
    revised["close"] = 999.0
    store.append("AAA", revised)
    assert store.read("AAA")["close"].iloc[-1] == 999.0


def test_last_date_and_status(tmp_path):
    store = PriceStore(tmp_path)
    assert store.last_date("NOPE") is None
    assert store.status()["symbol_count"] == 0
    assert "empty" in store.status_text().lower()
    store.write("AAA", make_frame("2024-01-01", 10), source="fake")
    store.write("BBB", make_frame("2024-01-10", 10), source="fake")
    st = store.status()
    assert st["symbol_count"] == 2
    assert st["min_date"] == "2024-01-01"
    assert st["max_date"] == "2024-01-23"
    assert st["sources"] == ["fake"]
    assert store.last_date("AAA") == pd.Timestamp("2024-01-12")


def test_index_symbol_stored_like_any_other(tmp_path):
    store = PriceStore(tmp_path)
    store.write("^CRSLDX", make_frame(periods=5))
    assert store.has("^CRSLDX")
    assert "^CRSLDX" in store.symbols()


def test_get_prices_alignment_union_calendar(tmp_path):
    store = PriceStore(tmp_path)
    a = make_frame("2024-01-01", 10)
    b = make_frame("2024-01-05", 10, base=50, seed=1)
    store.write("AAA", a)
    store.write("BBB", b)
    panel = store.get_prices(["AAA", "BBB", "MISSING"])
    assert list(panel.columns) == ["AAA", "BBB"]
    assert panel.index.equals(a.index.union(b.index))
    assert panel["BBB"].iloc[:2].isna().all()      # BBB starts later: NaN, not filled
    assert panel["AAA"].notna().sum() == 10


def test_get_prices_fields(tmp_path):
    store = PriceStore(tmp_path)
    frame = make_frame(periods=5)
    store.write("AAA", frame)
    pd.testing.assert_series_equal(
        store.get_prices(["AAA"], field="open")["AAA"], frame["open"].rename("AAA"), check_freq=False
    )
    assert (store.get_prices(["AAA"], field="adj_close")["AAA"].values == frame["adj_close"].values).all()
    with pytest.raises(ValueError):
        store.get_prices(["AAA"], field="nope")


def test_get_prices_warmup_calendar_days(tmp_path):
    store = PriceStore(tmp_path)
    frame = make_frame("2024-01-01", 60)
    store.write("AAA", frame)
    plain = store.get_prices(["AAA"], start="2024-02-01")
    warm = store.get_prices(["AAA"], start="2024-02-01", warmup_days=14)
    assert plain.index.min() >= pd.Timestamp("2024-02-01")
    assert warm.index.min() >= pd.Timestamp("2024-01-18")
    assert warm.index.min() < pd.Timestamp("2024-02-01")


def test_get_prices_warmup_bars(tmp_path):
    store = PriceStore(tmp_path)
    frame = make_frame("2024-01-01", 60)
    store.write("AAA", frame)
    panel = store.get_prices(["AAA"], start="2024-02-01", warmup_bars=10)
    before = panel.index[panel.index < pd.Timestamp("2024-02-01")]
    assert len(before) == 10
    # asking for more warm-up than exists just returns what is there
    big = store.get_prices(["AAA"], start="2024-02-01", warmup_bars=1000)
    assert big.index.min() == frame.index.min()


def test_get_prices_end_and_module_function(tmp_path):
    store = PriceStore(tmp_path)
    store.write("AAA", make_frame("2024-01-01", 30))
    panel = get_prices(["AAA"], start="2024-01-10", end="2024-01-20", base=tmp_path)
    assert panel.index.min() >= pd.Timestamp("2024-01-10")
    assert panel.index.max() <= pd.Timestamp("2024-01-20")


def test_get_prices_empty_store(tmp_path):
    assert PriceStore(tmp_path).get_prices(["AAA"]).empty


def test_normalise_accepts_tz_aware_and_date_column(tmp_path):
    store = PriceStore(tmp_path)
    frame = make_frame(periods=5)
    frame.index = frame.index.tz_localize("Asia/Kolkata") + pd.Timedelta(hours=9)
    store.write("AAA", frame.reset_index().rename(columns={"index": "date"}))
    out = store.read("AAA")
    assert out.index.tz is None
    assert (out.index == out.index.normalize()).all()


def test_metadata_records_source_and_schema(tmp_path):
    store = PriceStore(tmp_path)
    store.write("AAA", make_frame(periods=5), source="fake")
    meta = PriceStore(tmp_path).metadata()   # fresh instance reads the JSON
    assert meta["schema_version"] == 1
    assert meta["symbols"]["AAA"]["source"] == "fake"
    assert meta["symbols"]["AAA"]["last_date"] == "2024-01-05"
