"""Universe definitions: Nifty 500 (dated snapshots) and the ETF list.

* The Nifty 500 list is downloaded by an injected ``UniverseFetcher`` and saved
  as ``data/universe/nifty500_YYYY-MM-DD.csv`` on every update.
* Snapshots only start accumulating from the first update, so historical
  backtests still carry survivorship bias (NSE publishes today's list only).
* The ETF list lives in ``core/data/etf_universe.py`` (committed with the code).
* Symbols are NSE symbols (``RELIANCE``); the Yahoo ticker is ``RELIANCE.NS``.
  Index symbols such as ``^CRSLDX`` are stored and fetched as they are.
"""

import re
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from core import paths
from core.data.etf_universe import ETF_UNIVERSE

BENCHMARK_SYMBOL = "^CRSLDX"  # Nifty 500 index (comparison / regime only)
YF_SUFFIX = ".NS"

_SNAPSHOT_RE = re.compile(r"^nifty500_(\d{4}-\d{2}-\d{2})\.csv$")


# ------------------------------------------------------ symbol mapping ---

def to_yf_ticker(symbol: str) -> str:
    """NSE symbol -> yfinance ticker (``+.NS``); index symbols are unchanged."""
    if symbol.startswith("^") or symbol.endswith(YF_SUFFIX):
        return symbol
    return symbol + YF_SUFFIX


def from_yf_ticker(ticker: str) -> str:
    """yfinance ticker -> NSE symbol (strips ``.NS``)."""
    if ticker.endswith(YF_SUFFIX):
        return ticker[: -len(YF_SUFFIX)]
    return ticker


def ticker_map(symbols) -> dict:
    """``{symbol: yfinance ticker}``."""
    return {s: to_yf_ticker(s) for s in symbols}


# ------------------------------------------------------------------ ETFs ---

def etf_symbols() -> List[str]:
    return [sym for sym, _, _ in ETF_UNIVERSE]


def etf_categories() -> dict:
    """``{symbol: category}`` for the ETF list."""
    return {sym: cat for sym, _, cat in ETF_UNIVERSE}


def etf_frame() -> pd.DataFrame:
    """ETF list as a DataFrame with ``Symbol``, ``Industry`` (category), ``Ticker``."""
    return pd.DataFrame(
        [(sym, cat, yf) for sym, yf, cat in ETF_UNIVERSE],
        columns=["Symbol", "Industry", "Ticker"],
    )


# ------------------------------------------------- Nifty 500 snapshots ---

def _date_str(value) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def save_nifty500_snapshot(df: pd.DataFrame, on_date=None, base=None) -> Path:
    """Write the list to ``data/universe/nifty500_YYYY-MM-DD.csv`` (overwrites that day)."""
    day = _date_str(on_date if on_date is not None else date.today())
    path = paths.nifty500_snapshot_file(day, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def list_snapshots(base=None) -> List[Tuple[pd.Timestamp, Path]]:
    """All dated snapshots as ``(date, path)``, oldest first."""
    folder = paths.universe_dir(base)
    if not folder.is_dir():
        return []
    found = []
    for path in folder.iterdir():
        match = _SNAPSHOT_RE.match(path.name)
        if match:
            found.append((pd.Timestamp(match.group(1)), path))
    return sorted(found, key=lambda item: item[0])


def _read_snapshot(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def latest_snapshot(base=None) -> Optional[pd.DataFrame]:
    """The most recent Nifty 500 snapshot, or ``None`` if none exists."""
    snaps = list_snapshots(base)
    return _read_snapshot(snaps[-1][1]) if snaps else None


def snapshot_valid_at(on_date, base=None) -> Optional[pd.DataFrame]:
    """Snapshot in force on ``on_date``: the latest one dated on or before it.

    Returns ``None`` when no snapshot is that old. Stub-friendly: until
    snapshots have accumulated, callers should fall back to
    :func:`latest_snapshot` (and report survivorship bias).
    """
    target = pd.Timestamp(on_date).normalize()
    chosen = None
    for snap_date, path in list_snapshots(base):
        if snap_date <= target:
            chosen = path
        else:
            break
    return _read_snapshot(chosen) if chosen is not None else None


def update_nifty500_snapshot(universe_fetcher, on_date=None, base=None) -> pd.DataFrame:
    """Fetch the current list (via the injected fetcher) and save a dated snapshot."""
    df = universe_fetcher.fetch_universe()
    save_nifty500_snapshot(df, on_date=on_date, base=base)
    return df


def nifty500_symbols(df: Optional[pd.DataFrame] = None, base=None) -> List[str]:
    """Symbols from ``df`` or the latest snapshot (empty list if none)."""
    if df is None:
        df = latest_snapshot(base)
    if df is None:
        return []
    return [str(s).strip() for s in df["Symbol"]]


def load_universe_symbols(kind: str, base=None) -> List[str]:
    """Symbols for ``kind`` in ``{"nifty500", "etf", "all"}``, de-duplicated, order kept."""
    kind = kind.lower()
    if kind == "nifty500":
        symbols = nifty500_symbols(base=base)
    elif kind == "etf":
        symbols = etf_symbols()
    elif kind == "all":
        symbols = nifty500_symbols(base=base) + etf_symbols()
    else:
        raise ValueError("unknown universe '{}' (use nifty500, etf or all)".format(kind))
    return list(dict.fromkeys(symbols))
