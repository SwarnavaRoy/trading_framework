"""Parquet price store: one file per symbol plus a small metadata JSON.

Layout (under ``data/`` by default, or any ``base`` folder given to the class)::

    data/prices/<symbol>.parquet   columns: date, open, high, low, close, adj_close, volume
    data/metadata.json             schema version + per-symbol last date / source

Index series such as ``^CRSLDX`` are stored exactly the same way.

What ``close`` and ``adj_close`` mean
-------------------------------------
Data comes from yfinance with ``auto_adjust=False`` (as in V1):

* ``close``     - the RAW close as traded on that day. It is NOT adjusted for
  splits or dividends, so it jumps on a split/bonus day. ``open``, ``high``,
  ``low`` are raw too. Use it for order prices and position sizing.
* ``adj_close`` - Yahoo's ``Adj Close``: back-adjusted for splits and
  dividends, so returns computed from it are continuous. Use it for momentum
  and other return-based signals when you want split-safe history.

V1 parity uses ``close`` (``get_prices(..., field="close")``, the default).
Whether a strategy should use ``adj_close`` is a Sub-Task 3/5 decision.

Dates are tz-naive, date-only (midnight) timestamps, sorted ascending and
unique per symbol.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from core import paths

SCHEMA_VERSION = 1
PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
FIELDS = PRICE_COLUMNS


def normalise_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean OHLCV frame indexed by date.

    Accepts the date either as the index or as a ``date`` column; column names
    are matched case-insensitively. Missing ``adj_close`` defaults to ``close``;
    other missing columns become NaN. Result: float columns in
    :data:`PRICE_COLUMNS`, tz-naive normalised ascending unique ``date`` index
    (last duplicate wins). Raises ``ValueError`` if there is no ``close``.
    """
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    if "date" in out.columns:
        out = out.set_index("date")
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "date"
    if "close" not in out.columns:
        raise ValueError("price data has no 'close' column")
    if "adj_close" not in out.columns:
        out["adj_close"] = out["close"]
    for col in PRICE_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan")
    out = out[PRICE_COLUMNS].astype("float64")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _fmt(ts) -> Optional[str]:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


class PriceStore:
    """Local Parquet price store.

    ``base`` defaults to ``data/`` (via :mod:`core.paths`); tests pass a
    temporary folder.
    """

    def __init__(self, base=None):
        self.base = Path(base) if base is not None else paths.data_dir()
        self._meta: Optional[dict] = None

    # ------------------------------------------------------- locations ---
    @property
    def prices_dir(self) -> Path:
        return paths.prices_dir(self.base)

    @property
    def metadata_path(self) -> Path:
        return paths.metadata_file(self.base)

    def _file(self, symbol: str) -> Path:
        if not symbol or "/" in symbol or "\\" in symbol:
            raise ValueError("invalid symbol: {!r}".format(symbol))
        return self.prices_dir / "{}.parquet".format(symbol)

    # -------------------------------------------------------- metadata ---
    def metadata(self) -> dict:
        if self._meta is None:
            path = self.metadata_path
            if path.exists():
                try:
                    self._meta = json.loads(path.read_text(encoding="utf-8"))
                except ValueError:
                    self._meta = None
            if not isinstance(self._meta, dict):
                self._meta = {}
            self._meta.setdefault("schema_version", SCHEMA_VERSION)
            self._meta.setdefault("symbols", {})
        return self._meta

    def _save_metadata(self) -> None:
        meta = self.metadata()
        meta["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    def _record(self, symbol: str, frame: pd.DataFrame, source: str) -> None:
        self.metadata()["symbols"][symbol] = {
            "first_date": _fmt(frame.index.min()),
            "last_date": _fmt(frame.index.max()),
            "rows": int(len(frame)),
            "source": source,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save_metadata()

    # ----------------------------------------------------------- write ---
    def has(self, symbol: str) -> bool:
        return self._file(symbol).exists()

    def write(self, symbol: str, df: pd.DataFrame, source: str = "unknown") -> int:
        """Replace the stored history of ``symbol``. Returns the row count."""
        frame = normalise_frame(df)
        frame = frame[frame["close"].notna()]
        path = self._file(symbol)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.reset_index().to_parquet(path, index=False)
        self._record(symbol, frame, source)
        return len(frame)

    def append(self, symbol: str, df: pd.DataFrame, source: str = "unknown") -> int:
        """Merge new rows into the stored history (incremental update).

        Rows are merged on date: dates not yet stored are added, dates that
        overlap are replaced by the new values (this lets the updater re-fetch
        a few days to pick up revisions). The result is sorted and unique.
        Returns the number of NEW dates added.
        """
        new = normalise_frame(df)
        new = new[new["close"].notna()]
        if new.empty:
            return 0
        old = self.read(symbol)
        if old.empty:
            self.write(symbol, new, source)
            return len(new)
        added = int((~new.index.isin(old.index)).sum())
        merged = pd.concat([old, new])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        path = self._file(symbol)
        merged.reset_index().to_parquet(path, index=False)
        self._record(symbol, merged, source)
        return added

    # ------------------------------------------------------------ read ---
    def read(self, symbol: str, start=None, end=None) -> pd.DataFrame:
        """History of one symbol (date index, OHLCV columns); empty frame if unknown."""
        path = self._file(symbol)
        if not path.exists():
            empty = pd.DataFrame(columns=PRICE_COLUMNS, dtype="float64")
            empty.index = pd.DatetimeIndex([], name="date")
            return empty
        frame = normalise_frame(pd.read_parquet(path))
        if start is not None:
            frame = frame[frame.index >= pd.Timestamp(start)]
        if end is not None:
            frame = frame[frame.index <= pd.Timestamp(end)]
        return frame

    def symbols(self) -> List[str]:
        if not self.prices_dir.is_dir():
            return []
        return sorted(p.stem for p in self.prices_dir.glob("*.parquet"))

    def last_date(self, symbol: str) -> Optional[pd.Timestamp]:
        """Last stored date of ``symbol`` or ``None`` if not stored."""
        if not self.has(symbol):
            return None
        entry = self.metadata()["symbols"].get(symbol)
        if entry and entry.get("last_date"):
            return pd.Timestamp(entry["last_date"])
        frame = self.read(symbol)
        return None if frame.empty else frame.index.max()

    # ---------------------------------------------------------- status ---
    def status(self) -> dict:
        """Summary: symbol count, overall min/max date, source(s), schema version."""
        syms = self.symbols()
        firsts, lasts = [], []
        sources = set()
        for sym in syms:
            frame = self.read(sym)
            if frame.empty:
                continue
            firsts.append(frame.index.min())
            lasts.append(frame.index.max())
            entry = self.metadata()["symbols"].get(sym)
            if entry:
                sources.add(entry.get("source", "unknown"))
        return {
            "symbol_count": len(syms),
            "min_date": _fmt(min(firsts)) if firsts else None,
            "max_date": _fmt(max(lasts)) if lasts else None,
            "sources": sorted(sources),
            "schema_version": self.metadata().get("schema_version", SCHEMA_VERSION),
            "updated_at": self.metadata().get("updated_at"),
            "location": self.base.name + "/",
        }

    def status_text(self) -> str:
        st = self.status()
        if st["symbol_count"] == 0:
            return "Price store is empty (no symbols). Run 'data update' or 'data import <folder>'."
        return "\n".join(
            [
                "Price store: {}".format(st["location"]),
                "  symbols      : {}".format(st["symbol_count"]),
                "  date range   : {} to {}".format(st["min_date"], st["max_date"]),
                "  sources      : {}".format(", ".join(st["sources"]) or "unknown"),
                "  last update  : {}".format(st["updated_at"] or "unknown"),
                "  schema       : v{}".format(st["schema_version"]),
            ]
        )

    # ------------------------------------------------------ get_prices ---
    def get_prices(
        self,
        symbols: Iterable[str],
        start=None,
        end=None,
        field: str = "close",
        warmup_days: int = 0,
        warmup_bars: int = 0,
    ) -> pd.DataFrame:
        """Aligned price panel (rows = dates, columns = symbols).

        ``field`` is one of ``open, high, low, close, adj_close, volume``.
        Dates are the union of all symbols' dates, ascending; a symbol with no
        row on a date has NaN there (no forward fill). Symbols with no stored
        data are omitted from the columns.

        Warm-up lets callers ask for history before ``start``:

        * ``warmup_days``  - extend the start back by this many CALENDAR days.
        * ``warmup_bars``  - additionally extend back by this many TRADING
          rows (union calendar) before ``start``, e.g. 252 for a 12-month
          lookback.

        The returned frame therefore begins earlier than ``start``; callers
        slice from ``start`` afterwards. ``start=None`` returns everything up
        to ``end``.
        """
        if field not in FIELDS:
            raise ValueError("unknown field '{}' (use one of {})".format(field, FIELDS))
        columns: Dict[str, pd.Series] = {}
        for sym in symbols:
            frame = self.read(sym)
            if frame.empty:
                continue
            columns[sym] = frame[field]
        if not columns:
            return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
        panel = pd.DataFrame(columns).sort_index()
        panel.index.name = "date"
        if start is not None:
            first = pd.Timestamp(start)
            if warmup_days:
                first = first - pd.Timedelta(days=int(warmup_days))
            if warmup_bars:
                before = panel.index[panel.index < first]
                if len(before) > 0:
                    first = before[max(len(before) - int(warmup_bars), 0)]
            panel = panel[panel.index >= first]
        if end is not None:
            panel = panel[panel.index <= pd.Timestamp(end)]
        return panel


def get_prices(
    symbols: Iterable[str],
    start=None,
    end=None,
    field: str = "close",
    warmup_days: int = 0,
    warmup_bars: int = 0,
    base=None,
) -> pd.DataFrame:
    """Module-level shortcut: ``PriceStore(base).get_prices(...)``."""
    return PriceStore(base).get_prices(
        symbols, start=start, end=end, field=field,
        warmup_days=warmup_days, warmup_bars=warmup_bars,
    )
