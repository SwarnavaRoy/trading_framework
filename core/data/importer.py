"""Offline import: load price CSV / Parquet files from a folder into the store.

Lets data be prepared on one system and copied to another. One file per
symbol; the symbol is taken from the file name (``RELIANCE.csv`` ->
``RELIANCE``; ``RELIANCE.NS.csv`` -> ``RELIANCE``; ``^CRSLDX.csv`` stays
``^CRSLDX``).

Columns are matched case-insensitively. Accepted names (first match wins):

=========  =====================================================
date       date, datetime, timestamp, day
open       open
high       high
low        low
close      close, close_price, last
adj_close  adj_close, adj close, adjusted_close, adjclose
volume     volume, vol, qty
=========  =====================================================

``close`` is required; a missing ``adj_close`` defaults to ``close``. Imported
rows are merged into existing history (new dates added, overlaps replaced).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List

import pandas as pd

from core.data.store import PriceStore
from core.data.universe import from_yf_ticker

SOURCE = "import"
SUPPORTED_SUFFIXES = {".csv", ".parquet", ".pq"}

COLUMN_ALIASES = {
    "date": ["date", "datetime", "timestamp", "day"],
    "open": ["open"],
    "high": ["high"],
    "low": ["low"],
    "close": ["close", "close_price", "last"],
    "adj_close": ["adj_close", "adj close", "adjusted_close", "adjclose"],
    "volume": ["volume", "vol", "qty"],
}


@dataclass
class ImportSummary:
    files_found: int = 0
    symbols_imported: int = 0
    new_rows: int = 0
    skipped: List[str] = field(default_factory=list)   # "<file>: reason"

    def text(self) -> str:
        lines = [
            "Import summary",
            "  files found      : {}".format(self.files_found),
            "  symbols imported : {} ({} new rows)".format(self.symbols_imported, self.new_rows),
            "  skipped          : {}".format(len(self.skipped)),
        ]
        lines += ["    " + s for s in self.skipped[:20]]
        return "\n".join(lines)


def symbol_from_filename(path) -> str:
    """``RELIANCE.NS.csv`` -> ``RELIANCE``; ``^CRSLDX.parquet`` -> ``^CRSLDX``."""
    return from_yf_ticker(Path(path).stem).strip()


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename input columns to the store schema; raises ``ValueError`` if date/close is absent."""
    lowered = {str(c).strip().lower(): c for c in df.columns}
    rename = {}
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lowered:
                rename[lowered[alias]] = target
                break
    out = df.rename(columns=rename)
    for needed in ("date", "close"):
        if needed not in out.columns:
            raise ValueError("no '{}' column (found: {})".format(needed, list(df.columns)))
    return out[[c for c in COLUMN_ALIASES if c in out.columns]]


def read_price_file(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def import_folder(
    folder,
    store: PriceStore,
    log: Callable[[str], None] = print,
) -> ImportSummary:
    """Import every CSV/Parquet file in ``folder`` (non-recursive) into ``store``."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError("import folder not found: {}".format(folder))
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    summary = ImportSummary(files_found=len(files))
    for path in files:
        symbol = symbol_from_filename(path)
        try:
            frame = map_columns(read_price_file(path))
            added = store.append(symbol, frame, source=SOURCE)
        except Exception as exc:
            summary.skipped.append("{}: {}".format(path.name, exc))
            log("Warning: skipped {} ({})".format(path.name, exc))
            continue
        summary.symbols_imported += 1
        summary.new_rows += added
    return summary
