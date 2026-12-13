"""Price data interface used by the engine and the backtest.

``PriceData`` is a small structural protocol: anything with ``closes``, ``opens``,
``calendar``, ``index_close`` and ``meta`` works, so tests can build it from synthetic
frames and the CLI builds it from the Parquet store with ``load_price_data``.

* ``closes``      dates x symbols, RAW close, NaN where a symbol has no bar (no forward fill).
* ``opens``       same shape/orientation for the open (may be ``None``; fills then fall back
                  to the close with a recorded note).
* ``calendar``    sorted trading dates (default: the benchmark index dates, else the union of
                  the closes' dates).
* ``index_close`` Series of benchmark closes (regime filter and the benchmark series), or ``None``.
* ``meta``        ``{symbol: category}`` (industry / ETF category), may be empty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, runtime_checkable

import pandas as pd

from core.schedule import clean_calendar


@runtime_checkable
class PriceData(Protocol):
    closes: pd.DataFrame
    opens: Optional[pd.DataFrame]
    calendar: pd.DatetimeIndex
    index_close: Optional[pd.Series]
    meta: Dict[str, str]


def _norm_index(obj):
    """Sorted, unique, tz-naive, midnight DatetimeIndex on a frame or series."""
    if obj is None:
        return None
    idx = pd.DatetimeIndex(obj.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = obj.copy()
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


@dataclass
class PriceFrames:
    """Concrete ``PriceData`` built from in-memory frames (tests, loaders)."""

    closes: pd.DataFrame
    opens: Optional[pd.DataFrame] = None
    index_close: Optional[pd.Series] = None
    calendar: Optional[pd.DatetimeIndex] = None
    meta: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.closes = _norm_index(self.closes)
        if self.opens is not None:
            self.opens = _norm_index(self.opens)
        if self.index_close is not None:
            self.index_close = _norm_index(self.index_close.dropna())
            if len(self.index_close) == 0:
                self.index_close = None
        if self.calendar is None:
            if self.index_close is not None:
                self.calendar = self.index_close.index
            else:
                self.calendar = self.closes.index
        self.calendar = clean_calendar(self.calendar)


def resolve_symbols(strategy, store) -> List[str]:
    """Symbols to load for a strategy: explicit list, ETF list, or the Nifty 500 snapshot.

    If no Nifty 500 snapshot exists, falls back to every stored symbol that is not an index
    (names starting with ``^``); a note is returned by ``load_price_data``.
    """
    from core.data import universe as uni

    if isinstance(strategy.universe, tuple):
        return list(strategy.universe)
    if strategy.universe == "etf":
        return uni.etf_symbols()
    syms = uni.nifty500_symbols(base=store.base)
    if not syms:
        syms = [s for s in store.symbols() if not s.startswith("^")]
    return syms


def load_price_data(
    strategy,
    store=None,
    start=None,
    end=None,
    symbols: Optional[Sequence[str]] = None,
    history_start=None,
    warmup_bars: int = 300,
    calendar: str = "index",
) -> PriceFrames:
    """Build ``PriceFrames`` from the Parquet store via ``PriceStore.get_prices``.

    ``start``/``end`` bound the backtest; ``warmup_bars`` extra trading rows are loaded before
    ``start`` (>= 262 for the default momentum score). ``history_start`` overrides the first
    loaded date exactly (no warm-up arithmetic) - used by the V1 parity test, because the
    monthly RSI is an EWM whose value depends on how far back the history starts.
    ``calendar`` is ``"index"`` (benchmark dates, default; falls back to the union of closes
    when the benchmark is not stored) or ``"union"`` (V1 uses the union of stock dates).
    """
    from core.data.store import PriceStore

    store = store if store is not None else PriceStore()
    notes: List[str] = []
    syms = [s for s in (symbols if symbols is not None else resolve_symbols(strategy, store))
            if s != strategy.benchmark and not s.startswith("^")]
    if symbols is None and not isinstance(strategy.universe, tuple) and strategy.universe == "nifty500":
        from core.data import universe as uni

        if not uni.nifty500_symbols(base=store.base):
            notes.append("no Nifty 500 snapshot found: used every stored non-index symbol")

    first = history_start if history_start is not None else start
    extra = {} if history_start is not None else {"warmup_bars": warmup_bars}
    closes = store.get_prices(syms, start=first, end=end, field="close", **extra)
    opens = store.get_prices(syms, start=first, end=end, field="open", **extra)
    missing = [s for s in syms if s not in closes.columns]
    if missing:
        notes.append(f"{len(missing)} universe symbol(s) not in the store (e.g. {missing[:5]})")

    index_close = None
    bench = store.read(strategy.benchmark)
    if not bench.empty:
        index_close = bench["close"]
        if len(closes.index):
            index_close = index_close[index_close.index >= closes.index.min()]
        if end is not None:
            index_close = index_close[index_close.index <= pd.Timestamp(end)]
    else:
        notes.append(f"benchmark {strategy.benchmark} not in the store")

    cal = None
    if calendar == "union" or index_close is None or len(index_close.dropna()) == 0:
        cal = closes.index
    elif calendar != "index":
        raise ValueError("calendar must be 'index' or 'union'")

    cats: Dict[str, str] = {}
    if isinstance(strategy.universe, str) and strategy.universe == "etf":
        from core.data import universe as uni

        cats = uni.etf_categories()
    elif isinstance(strategy.universe, str):
        from core.data import universe as uni

        snap = uni.latest_snapshot(store.base)
        if snap is not None and "Industry" in snap.columns:
            cats = dict(zip(snap["Symbol"].astype(str).str.strip(), snap["Industry"].astype(str)))

    return PriceFrames(closes=closes, opens=opens, index_close=index_close,
                       calendar=cal, meta=cats, notes=notes)
