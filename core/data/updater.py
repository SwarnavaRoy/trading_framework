"""Incremental price updater.

``update_all`` decides, per symbol, which date range is missing, fetches only
that range in batches through the injected fetcher, appends it to the store and
updates metadata. A failed batch is logged and skipped; it never aborts the run.

This module makes no network calls itself. The caller passes a fetcher
(``YFinanceFetcher`` in production, a fake in tests).
"""

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Dict, List, Optional

import pandas as pd

from core.data.fetch import DEFAULT_BATCH_SIZE, FetchError
from core.data.store import PriceStore
from core.data.universe import from_yf_ticker, to_yf_ticker

DEFAULT_HISTORY_YEARS = 12   # first run: fetch today minus ~12 years
DEFAULT_OVERLAP_DAYS = 5     # re-fetch a few days to pick up revisions


@dataclass
class UpdateSummary:
    requested: int = 0
    updated: int = 0            # symbols that gained at least one new date
    up_to_date: int = 0         # fetched fine, nothing new
    new_rows: int = 0
    batches: int = 0
    failed_batches: int = 0
    failed_symbols: List[str] = field(default_factory=list)   # in a failed batch
    no_data_symbols: List[str] = field(default_factory=list)  # batch ok, symbol absent
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed_batches == 0

    def text(self) -> str:
        lines = [
            "Update summary",
            "  symbols requested : {}".format(self.requested),
            "  updated           : {} ({} new rows)".format(self.updated, self.new_rows),
            "  already current   : {}".format(self.up_to_date),
            "  batches           : {} ({} failed)".format(self.batches, self.failed_batches),
            "  no data returned  : {}".format(len(self.no_data_symbols)),
            "  failed symbols    : {}".format(len(self.failed_symbols)),
        ]
        if self.no_data_symbols:
            lines.append("  no-data sample    : " + ", ".join(self.no_data_symbols[:10]))
        if self.failed_symbols:
            lines.append("  failed sample     : " + ", ".join(self.failed_symbols[:10]))
        return "\n".join(lines)


def _start_for(last: Optional[pd.Timestamp], default_start: pd.Timestamp, overlap_days: int):
    if last is None:
        return default_start
    return last - pd.Timedelta(days=overlap_days)


def update_all(
    fetcher,
    store: PriceStore,
    universe: List[str],
    default_start=None,
    end=None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    overlap_days: int = DEFAULT_OVERLAP_DAYS,
    today=None,
    pause: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> UpdateSummary:
    """Bring the store up to date for ``universe`` (a list of NSE symbols).

    * New symbol: fetched from ``default_start`` (default: ``today`` minus
      ~12 years).
    * Known symbol: fetched from ``last_date - overlap_days``; only dates
      not yet stored are counted as new, overlapping days are refreshed.
    * Symbols are grouped by start date, then fetched in batches of
      ``batch_size``. A batch that raises is logged and skipped.
    * ``end`` is inclusive; ``None`` means "up to latest".
    * ``pause`` seconds between batches (V1 used 1s; the CLI passes it, tests 0).
    """
    summary = UpdateSummary()
    today_ts = pd.Timestamp(today if today is not None else date.today()).normalize()
    if default_start is None:
        default_start = today_ts - pd.DateOffset(years=DEFAULT_HISTORY_YEARS)
    default_start = pd.Timestamp(default_start).normalize()
    source = getattr(fetcher, "name", "unknown")

    symbols = list(dict.fromkeys(universe))
    summary.requested = len(symbols)

    groups: Dict[pd.Timestamp, List[str]] = {}
    for sym in symbols:
        start = _start_for(store.last_date(sym), default_start, overlap_days)
        groups.setdefault(start, []).append(sym)

    first_batch = True
    for start in sorted(groups):
        group = groups[start]
        for i in range(0, len(group), batch_size):
            batch = group[i:i + batch_size]
            tickers = [to_yf_ticker(s) for s in batch]
            if not first_batch and pause:
                sleep(pause)
            first_batch = False
            summary.batches += 1
            try:
                result = fetcher.fetch_prices(tickers, start.strftime("%Y-%m-%d"), end)
            except Exception as exc:  # FetchError or anything the fetcher raises
                summary.failed_batches += 1
                summary.failed_symbols.extend(batch)
                msg = "Warning: batch {} ({} symbols from {}) failed: {}".format(
                    summary.batches, len(batch), start.date(), exc
                )
                summary.warnings.append(msg)
                log(msg)
                continue

            by_symbol = {from_yf_ticker(t): frame for t, frame in result.items()}
            for sym in batch:
                frame = by_symbol.get(sym)
                if frame is None or len(frame) == 0:
                    summary.no_data_symbols.append(sym)
                    continue
                try:
                    added = store.append(sym, frame, source=source)
                except Exception as exc:
                    summary.failed_symbols.append(sym)
                    msg = "Warning: could not store {}: {}".format(sym, exc)
                    summary.warnings.append(msg)
                    log(msg)
                    continue
                if added > 0:
                    summary.updated += 1
                    summary.new_rows += added
                else:
                    summary.up_to_date += 1
    return summary
