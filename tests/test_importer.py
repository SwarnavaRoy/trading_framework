import pandas as pd
import pytest

from core.data.importer import import_folder, symbol_from_filename
from core.data.store import PriceStore
from tests.helpers import make_frame


def test_symbol_from_filename():
    assert symbol_from_filename("RELIANCE.csv") == "RELIANCE"
    assert symbol_from_filename("RELIANCE.NS.csv") == "RELIANCE"
    assert symbol_from_filename("^CRSLDX.parquet") == "^CRSLDX"


def test_csv_round_trip(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    frame = make_frame(periods=15)
    frame.reset_index().to_csv(src / "AAA.csv", index=False)
    store = PriceStore(tmp_path / "store")
    summary = import_folder(src, store, log=lambda m: None)
    assert summary.symbols_imported == 1 and summary.new_rows == 15
    pd.testing.assert_frame_equal(store.read("AAA"), frame, check_freq=False, rtol=1e-9)
    assert store.metadata()["symbols"]["AAA"]["source"] == "import"


def test_parquet_round_trip(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    frame = make_frame(periods=12)
    frame.reset_index().to_parquet(src / "BBB.parquet", index=False)
    store = PriceStore(tmp_path / "store")
    import_folder(src, store)
    pd.testing.assert_frame_equal(store.read("BBB"), frame, check_freq=False)


def test_column_mapping_is_case_insensitive_and_adj_defaults_to_close(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    frame = make_frame(periods=5)
    odd = frame.reset_index().rename(
        columns={"date": "Date", "open": "Open", "high": "High", "low": "Low",
                 "close": "Close", "volume": "Volume"}
    ).drop(columns=["adj_close"])
    odd.to_csv(src / "CCC.NS.csv", index=False)
    store = PriceStore(tmp_path / "store")
    import_folder(src, store)
    out = store.read("CCC")
    assert (out["adj_close"] == out["close"]).all()
    assert len(out) == 5


def test_import_merges_into_existing_history(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    full = make_frame(periods=20)
    store = PriceStore(tmp_path / "store")
    store.write("AAA", full.iloc[:10])
    full.reset_index().to_csv(src / "AAA.csv", index=False)
    summary = import_folder(src, store)
    assert summary.new_rows == 10
    assert len(store.read("AAA")) == 20


def test_bad_files_are_skipped_not_fatal(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    make_frame(periods=5).reset_index().to_csv(src / "GOOD.csv", index=False)
    pd.DataFrame({"foo": [1, 2]}).to_csv(src / "BAD.csv", index=False)
    (src / "notes.txt").write_text("ignored")
    store = PriceStore(tmp_path / "store")
    summary = import_folder(src, store, log=lambda m: None)
    assert summary.files_found == 2
    assert summary.symbols_imported == 1
    assert len(summary.skipped) == 1 and "BAD.csv" in summary.skipped[0]
    assert store.symbols() == ["GOOD"]


def test_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        import_folder(tmp_path / "nope", PriceStore(tmp_path / "store"))
