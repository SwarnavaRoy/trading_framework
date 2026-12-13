"""The ONLY place in the data layer that touches the network.

Everything else (updater, store, universe, quality, importer) receives a
fetcher as an argument, so tests pass a fake and never go online.

Two small interfaces:

* :class:`PriceFetcher` (alias :data:`Fetcher`) - ``fetch_prices(tickers, start, end)``
* :class:`UniverseFetcher` - ``fetch_universe()``

Implementations:

* :class:`YFinanceFetcher` - OHLCV from Yahoo Finance via ``yfinance``.
* :class:`NseUniverseFetcher` - Nifty 500 constituent CSV from the NSE archive.

``yfinance`` and ``requests`` are imported lazily inside methods, so importing
this module works on a machine without them. Nothing in this module runs a
network call at import time. Ported from ``N500_Momentum_V1.py``
(``load_universe``, ``extract_close``, ``normalise_index``, ``download_batch``).
"""

import io
import time
from datetime import timedelta
from typing import Callable, Dict, List, Optional, Protocol

import pandas as pd

from core import paths

DEFAULT_BATCH_SIZE = 50  # tickers per yfinance call (V1 BATCH_SIZE)

NSE_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/csv,*/*",
    "Referer": "https://www.nseindia.com/",
}

# Column names used everywhere in the store (see core/data/store.py).
PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]

_YF_FIELD_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


class FetchError(RuntimeError):
    """A download failed after all retries."""


class UniverseUnavailableError(FetchError):
    """The NSE list could not be downloaded and no cached copy exists."""


# ---------------------------------------------------------- interfaces ---

class PriceFetcher(Protocol):
    """Fetches daily OHLCV for one batch of tickers.

    ``name`` is recorded in the store metadata as the data source.
    ``fetch_prices`` returns ``{ticker: DataFrame}`` where each frame has a
    tz-naive, date-only ``DatetimeIndex`` and the columns in
    :data:`PRICE_COLUMNS`. Tickers with no data are simply absent. ``end`` is
    inclusive. It raises :class:`FetchError` if the call itself failed.
    """

    name: str

    def fetch_prices(
        self, tickers: List[str], start: str, end: Optional[str] = None
    ) -> Dict[str, pd.DataFrame]:
        ...


Fetcher = PriceFetcher


class UniverseFetcher(Protocol):
    """Returns the Nifty 500 list as a DataFrame with ``Symbol`` and ``Industry``."""

    def fetch_universe(self) -> pd.DataFrame:
        ...


# ------------------------------------------------- pure helper functions ---

def normalise_index(obj):
    """Make the index tz-naive and date-only so all lookups are consistent."""
    idx = pd.to_datetime(obj.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    obj = obj.copy()
    obj.index = idx.normalize()
    obj.index.name = "date"
    return obj


def _clean_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename yfinance fields, normalise the index, drop rows without a close."""
    out = frame.rename(columns=_YF_FIELD_MAP)
    if "close" not in out.columns:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    if "adj_close" not in out.columns:
        out["adj_close"] = out["close"]
    for col in PRICE_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan")
    out = normalise_index(out[PRICE_COLUMNS])
    out = out[out["close"].notna()]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.astype("float64")


def extract_ohlcv(raw, tickers) -> Dict[str, pd.DataFrame]:
    """Split a yfinance download result into ``{ticker: OHLCV frame}``.

    Handles both column orders of the MultiIndex (field, ticker) or
    (ticker, field), and the flat single-ticker layout. Extends V1
    ``extract_close`` from Close only to all of OHLCV + Adj Close.
    """
    if raw is None or len(raw) == 0:
        return {}
    cols = raw.columns
    result: Dict[str, pd.DataFrame] = {}
    if isinstance(cols, pd.MultiIndex):
        if "Close" in set(cols.get_level_values(0)):
            field_level = 0
        elif "Close" in set(cols.get_level_values(1)):
            field_level = 1
        else:
            return {}
        ticker_level = 1 - field_level
        for ticker in cols.get_level_values(ticker_level).unique():
            sub = raw.xs(ticker, level=ticker_level, axis=1)
            cleaned = _clean_ohlcv(sub)
            if len(cleaned) > 0:
                result[str(ticker)] = cleaned
    else:
        if "Close" not in cols:
            return {}
        cleaned = _clean_ohlcv(raw)
        if len(cleaned) > 0:
            result[str(tickers[0])] = cleaned
    return result


def parse_universe_csv(text: str) -> pd.DataFrame:
    """Parse the NSE Nifty 500 CSV text (same cleaning as V1 ``load_universe``)."""
    if "Symbol" not in text:
        raise ValueError("Unexpected response (no 'Symbol' column)")
    udf = pd.read_csv(io.StringIO(text))
    udf.columns = [c.strip() for c in udf.columns]
    udf["Symbol"] = udf["Symbol"].astype(str).str.strip()
    udf = udf.drop_duplicates(subset=["Symbol"]).reset_index(drop=True)
    if "Industry" not in udf.columns:
        udf["Industry"] = ""
    udf["Industry"] = udf["Industry"].astype(str).str.strip()
    return udf


# ----------------------------------------------------- yfinance fetcher ---

class YFinanceFetcher:
    """Daily OHLCV from Yahoo Finance (network; ``yfinance`` imported lazily).

    Uses ``auto_adjust=False`` exactly like V1: ``close`` is the raw close and
    ``adj_close`` is Yahoo's split- and dividend-adjusted close.
    """

    name = "yfinance"

    def __init__(
        self,
        attempts: int = 2,
        retry_pause: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ):
        self.attempts = attempts
        self.retry_pause = retry_pause
        self._sleep = sleep
        self._log = log

    def fetch_prices(self, tickers, start, end=None):
        tickers = list(tickers)
        if not tickers:
            return {}
        import yfinance as yf  # lazy: only needed when actually downloading

        # yfinance 'end' is exclusive; callers pass an inclusive date.
        yf_end = None
        if end is not None:
            yf_end = (pd.Timestamp(end) + timedelta(days=1)).strftime("%Y-%m-%d")
        yf_start = pd.Timestamp(start).strftime("%Y-%m-%d")

        last_error: Optional[Exception] = None
        for attempt in range(self.attempts):
            try:
                raw = yf.download(
                    tickers,
                    start=yf_start,
                    end=yf_end,
                    progress=False,
                    threads=True,
                    auto_adjust=False,
                    group_by="column",
                )
                result = extract_ohlcv(raw, tickers)
                if result:
                    return result
                last_error = None
            except Exception as exc:  # network / parsing problems
                last_error = exc
                self._log("Warning: batch download error ({})".format(exc))
            if attempt < self.attempts - 1:
                self._sleep(self.retry_pause)
        if last_error is not None:
            raise FetchError("yfinance batch failed: {}".format(last_error))
        return {}


# ----------------------------------------------------------- NSE fetcher ---

class NseUniverseFetcher:
    """Nifty 500 constituents from the NSE archive CSV (network; lazy ``requests``).

    On success the raw CSV is written to ``cache_path``. If all attempts fail
    the cached copy is used with a warning; if there is none, a clear
    :class:`UniverseUnavailableError` is raised. ``last_source`` is ``"nse"``
    or ``"cache"`` after a call.
    """

    def __init__(
        self,
        url: str = NSE_URL,
        cache_path=None,
        attempts: int = 3,
        timeout: int = 30,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ):
        self.url = url
        self.cache_path = cache_path
        self.attempts = attempts
        self.timeout = timeout
        self._sleep = sleep
        self._log = log
        self.last_source: Optional[str] = None

    def _cache(self):
        from pathlib import Path

        return Path(self.cache_path) if self.cache_path else paths.universe_cache_file()

    def fetch_universe(self) -> pd.DataFrame:
        import requests  # lazy: only needed when actually downloading

        cache = self._cache()
        text = None
        for attempt in range(1, self.attempts + 1):
            try:
                resp = requests.get(self.url, headers=NSE_HEADERS, timeout=self.timeout)
                resp.raise_for_status()
                text = resp.text
                parse_universe_csv(text)  # validates before caching
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(text, encoding="utf-8")
                self.last_source = "nse"
                break
            except Exception as exc:
                self._log(
                    "Warning: NSE download attempt {}/{} failed ({})".format(
                        attempt, self.attempts, exc
                    )
                )
                text = None
                self._sleep(2 * attempt)

        if text is None:
            if cache.exists():
                self._log(
                    "Warning: using cached Nifty 500 list ({}) because the NSE "
                    "download failed.".format(cache.name)
                )
                text = cache.read_text(encoding="utf-8")
                self.last_source = "cache"
            else:
                raise UniverseUnavailableError(
                    "Could not download the Nifty 500 list from NSE and no cached "
                    "copy exists at {}. Check the internet connection, or copy a "
                    "Nifty 500 CSV there.".format(cache.name)
                )
        return parse_universe_csv(text)
