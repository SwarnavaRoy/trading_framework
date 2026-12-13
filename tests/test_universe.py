import pandas as pd
import pytest

from core.data import universe as uni
from core.data.etf_universe import ETF_UNIVERSE
from core.data.fetch import (
    NseUniverseFetcher,
    UniverseUnavailableError,
    extract_ohlcv,
    parse_universe_csv,
)

CSV = (
    "Company Name,Industry,Symbol,Series,ISIN Code\n"
    "Reliance Industries Ltd.,Oil Gas & Consumable Fuels,RELIANCE,EQ,INE002A01018\n"
    "Tata Consultancy Services Ltd.,Information Technology, TCS ,EQ,INE467B01029\n"
    "Dup Co,Information Technology,TCS,EQ,X\n"
)


class FakeUniverseFetcher:
    def __init__(self, df):
        self.df = df

    def fetch_universe(self):
        return self.df


def test_ticker_mapping():
    assert uni.to_yf_ticker("RELIANCE") == "RELIANCE.NS"
    assert uni.to_yf_ticker("RELIANCE.NS") == "RELIANCE.NS"
    assert uni.to_yf_ticker("^CRSLDX") == "^CRSLDX"
    assert uni.from_yf_ticker("RELIANCE.NS") == "RELIANCE"
    assert uni.ticker_map(["A", "^X"]) == {"A": "A.NS", "^X": "^X"}


def test_etf_universe_ported():
    assert len(ETF_UNIVERSE) == 54
    assert "GOLDBEES" in uni.etf_symbols()
    assert uni.etf_categories()["GOLDBEES"] == "Gold_Silver"
    assert all(t == s + ".NS" for s, t, _ in ETF_UNIVERSE)
    frame = uni.etf_frame()
    assert list(frame.columns) == ["Symbol", "Industry", "Ticker"] and len(frame) == 54


def test_parse_universe_csv_cleans_and_dedupes():
    df = parse_universe_csv(CSV)
    assert list(df["Symbol"]) == ["RELIANCE", "TCS"]
    with pytest.raises(ValueError):
        parse_universe_csv("a,b\n1,2\n")


def test_dated_snapshot_saved_and_latest_found(tmp_path):
    df = parse_universe_csv(CSV)
    path = uni.save_nifty500_snapshot(df, on_date="2024-01-05", base=tmp_path)
    assert path.name == "nifty500_2024-01-05.csv"
    assert uni.latest_snapshot(tmp_path) is not None
    assert uni.nifty500_symbols(base=tmp_path) == ["RELIANCE", "TCS"]


def test_update_snapshot_uses_injected_fetcher(tmp_path):
    df = parse_universe_csv(CSV)
    uni.update_nifty500_snapshot(FakeUniverseFetcher(df), on_date="2024-02-01", base=tmp_path)
    assert (tmp_path / "universe" / "nifty500_2024-02-01.csv").exists()


def test_snapshot_valid_at_picks_latest_on_or_before(tmp_path):
    old = pd.DataFrame({"Symbol": ["OLD"], "Industry": ["x"]})
    new = pd.DataFrame({"Symbol": ["NEW"], "Industry": ["x"]})
    uni.save_nifty500_snapshot(old, "2024-01-01", tmp_path)
    uni.save_nifty500_snapshot(new, "2024-06-01", tmp_path)
    assert uni.snapshot_valid_at("2023-12-31", tmp_path) is None
    assert list(uni.snapshot_valid_at("2024-03-01", tmp_path)["Symbol"]) == ["OLD"]
    assert list(uni.snapshot_valid_at("2024-06-01", tmp_path)["Symbol"]) == ["NEW"]
    assert list(uni.latest_snapshot(tmp_path)["Symbol"]) == ["NEW"]
    assert [d.strftime("%Y-%m-%d") for d, _ in uni.list_snapshots(tmp_path)] == ["2024-01-01", "2024-06-01"]


def test_no_snapshot_returns_none_or_empty(tmp_path):
    assert uni.latest_snapshot(tmp_path) is None
    assert uni.snapshot_valid_at("2024-01-01", tmp_path) is None
    assert uni.nifty500_symbols(base=tmp_path) == []


def test_load_universe_symbols(tmp_path):
    uni.save_nifty500_snapshot(parse_universe_csv(CSV), "2024-01-01", tmp_path)
    assert uni.load_universe_symbols("nifty500", tmp_path) == ["RELIANCE", "TCS"]
    assert len(uni.load_universe_symbols("etf", tmp_path)) == 54
    assert len(uni.load_universe_symbols("all", tmp_path)) == 56
    with pytest.raises(ValueError):
        uni.load_universe_symbols("bogus", tmp_path)


def test_nse_fetcher_without_network_or_cache_raises_clear_error(tmp_path, monkeypatch):
    """requests.get is patched so nothing touches the network."""
    requests = pytest.importorskip("requests")

    def boom(*a, **k):
        raise requests.ConnectionError("offline (patched)")

    monkeypatch.setattr(requests, "get", boom)
    logs = []
    fetcher = NseUniverseFetcher(cache_path=tmp_path / "cache.csv", sleep=lambda s: None, log=logs.append)
    with pytest.raises(UniverseUnavailableError):
        fetcher.fetch_universe()
    assert len(logs) == 3          # three attempts


def test_nse_fetcher_falls_back_to_cache_with_warning(tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    cache = tmp_path / "cache.csv"
    cache.write_text(CSV, encoding="utf-8")
    logs = []
    fetcher = NseUniverseFetcher(cache_path=cache, sleep=lambda s: None, log=logs.append)
    df = fetcher.fetch_universe()
    assert list(df["Symbol"]) == ["RELIANCE", "TCS"]
    assert fetcher.last_source == "cache"
    assert any("cached" in m for m in logs)


def test_extract_ohlcv_handles_multiindex_both_orders():
    idx = pd.date_range("2024-01-01", periods=3, tz="Asia/Kolkata")
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    tickers = ["A.NS", "B.NS"]
    cols = pd.MultiIndex.from_product([fields, tickers])
    raw = pd.DataFrame(1.0, index=idx, columns=cols)
    out = extract_ohlcv(raw, tickers)
    assert set(out) == {"A.NS", "B.NS"}
    assert out["A.NS"].index.tz is None
    assert list(out["A.NS"].columns) == ["open", "high", "low", "close", "adj_close", "volume"]
    swapped = extract_ohlcv(raw.swaplevel(axis=1), tickers)
    assert set(swapped) == {"A.NS", "B.NS"}


def test_extract_ohlcv_flat_single_ticker_and_empty():
    idx = pd.date_range("2024-01-01", periods=3)
    raw = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0,
                        "Adj Close": 1.0, "Volume": 5.0}, index=idx)
    assert set(extract_ohlcv(raw, ["X.NS"])) == {"X.NS"}
    assert extract_ohlcv(pd.DataFrame(), ["X.NS"]) == {}
    assert extract_ohlcv(None, ["X.NS"]) == {}


def test_fetch_module_imports_without_network_libs():
    import sys

    import core.data.fetch  # noqa: F401  (yfinance/requests only imported inside methods)
    assert "yfinance" not in sys.modules
