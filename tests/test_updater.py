import pandas as pd

from core.data.store import PriceStore
from core.data.updater import update_all
from tests.helpers import FakeFetcher, make_frame

TODAY = "2024-03-01"


def _data(n=60):
    return {
        "AAA.NS": make_frame("2024-01-01", n, seed=1),
        "BBB.NS": make_frame("2024-01-01", n, base=50, seed=2),
        "^CRSLDX": make_frame("2024-01-01", n, base=1000, seed=3),
    }


def test_first_run_fetches_from_default_start(tmp_path):
    store = PriceStore(tmp_path)
    fetcher = FakeFetcher(_data())
    summary = update_all(
        fetcher, store, ["AAA", "BBB", "^CRSLDX"],
        default_start="2024-01-01", today=TODAY,
    )
    assert summary.requested == 3 and summary.updated == 3 and summary.ok
    assert fetcher.calls[0][1] == "2024-01-01"
    # symbols map to yfinance tickers, index unchanged
    assert set(fetcher.calls[0][0]) == {"AAA.NS", "BBB.NS", "^CRSLDX"}
    assert store.symbols() == ["AAA", "BBB", "^CRSLDX"]
    assert store.metadata()["symbols"]["AAA"]["source"] == "fake"


def test_default_start_is_about_twelve_years_back(tmp_path):
    fetcher = FakeFetcher(_data())
    update_all(fetcher, PriceStore(tmp_path), ["AAA"], today="2024-03-01")
    assert fetcher.calls[0][1] == "2012-03-01"


def test_incremental_update_appends_only_new_days(tmp_path):
    store = PriceStore(tmp_path)
    full = _data(60)
    first = {k: v.iloc[:40] for k, v in full.items()}
    update_all(FakeFetcher(first), store, ["AAA", "BBB"], default_start="2024-01-01", today=TODAY)
    assert len(store.read("AAA")) == 40
    last_before = store.last_date("AAA")

    fetcher = FakeFetcher(full)
    summary = update_all(fetcher, store, ["AAA", "BBB"], default_start="2024-01-01",
                         overlap_days=3, today=TODAY)
    # only the missing range (minus 3-day overlap) was requested
    assert fetcher.calls[0][1] == (last_before - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    assert summary.new_rows == 40          # 20 new days x 2 symbols, overlap not counted
    out = store.read("AAA")
    assert len(out) == 60 and out.index.is_unique
    pd.testing.assert_frame_equal(out, full["AAA.NS"], check_freq=False)


def test_second_update_with_no_new_data_is_a_no_op(tmp_path):
    store = PriceStore(tmp_path)
    data = _data(30)
    update_all(FakeFetcher(data), store, ["AAA"], default_start="2024-01-01", today=TODAY)
    summary = update_all(FakeFetcher(data), store, ["AAA"], default_start="2024-01-01", today=TODAY)
    assert summary.new_rows == 0 and summary.up_to_date == 1 and summary.updated == 0
    assert len(store.read("AAA")) == 30


def test_batches_of_requested_size(tmp_path):
    syms = ["S{}".format(i) for i in range(7)]
    data = {s + ".NS": make_frame(seed=i) for i, s in enumerate(syms)}
    fetcher = FakeFetcher(data)
    update_all(fetcher, PriceStore(tmp_path), syms, default_start="2024-01-01",
               batch_size=3, today=TODAY)
    assert [len(c[0]) for c in fetcher.calls] == [3, 3, 1]


def test_failed_batch_does_not_crash_and_others_are_stored(tmp_path):
    syms = ["S{}".format(i) for i in range(6)]
    data = {s + ".NS": make_frame(seed=i) for i, s in enumerate(syms)}
    fetcher = FakeFetcher(data, fail_if=lambda tickers: "S0.NS" in tickers)
    logs = []
    store = PriceStore(tmp_path)
    summary = update_all(fetcher, store, syms, default_start="2024-01-01",
                         batch_size=3, today=TODAY, log=logs.append)
    assert summary.failed_batches == 1 and not summary.ok
    assert sorted(summary.failed_symbols) == ["S0", "S1", "S2"]
    assert summary.updated == 3
    assert store.symbols() == ["S3", "S4", "S5"]
    assert any("failed" in m for m in logs)


def test_symbol_without_data_is_reported(tmp_path):
    data = {"AAA.NS": make_frame()}
    summary = update_all(FakeFetcher(data), PriceStore(tmp_path), ["AAA", "GHOST"],
                         default_start="2024-01-01", today=TODAY)
    assert summary.no_data_symbols == ["GHOST"]
    assert summary.updated == 1
    assert "Update summary" in summary.text()


def test_mixed_known_and_new_symbols_use_different_starts(tmp_path):
    store = PriceStore(tmp_path)
    data = _data(60)
    update_all(FakeFetcher({"AAA.NS": data["AAA.NS"].iloc[:30]}), store, ["AAA"],
               default_start="2024-01-01", today=TODAY)
    fetcher = FakeFetcher(data)
    update_all(fetcher, store, ["AAA", "BBB"], default_start="2024-01-01",
               overlap_days=2, today=TODAY)
    starts = {tuple(c[0]): c[1] for c in fetcher.calls}
    assert starts[("AAA.NS",)] != starts[("BBB.NS",)]
    assert starts[("BBB.NS",)] == "2024-01-01"
