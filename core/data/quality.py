"""Data-quality checks on the stored prices.

``run_quality`` returns a :class:`QualityReport` (structured issues plus a
printable summary). Checks:

* ``duplicate_dates`` - repeated dates in a stored file (should never happen
  through :class:`PriceStore`, but imported/hand-edited files may).
* ``non_positive``    - zero or negative prices in open/high/low/close/adj_close.
* ``jump``            - one-day close-to-close move above ``jump_threshold``
  (default 40%). Raw ``close`` jumps on splits/bonuses are expected; the report
  shows whether ``adj_close`` also jumped, to separate bad ticks from splits.
* ``gap``             - trading days of the reference calendar missing between a
  symbol's first and last date. The reference calendar is the index series
  (default ``^CRSLDX``) if stored, otherwise the union of all symbol dates.
* ``stale``           - last date more than ``stale_days`` calendar days behind
  the newest date in the store.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from core.data.store import PriceStore
from core.data.universe import BENCHMARK_SYMBOL

DEFAULT_JUMP_THRESHOLD = 0.40
DEFAULT_STALE_DAYS = 7
DEFAULT_MAX_GAP_REPORT = 20  # dates listed per symbol before truncating

PRICE_FIELDS = ["open", "high", "low", "close", "adj_close"]


@dataclass
class Issue:
    kind: str
    symbol: str
    detail: str
    dates: List[str] = field(default_factory=list)


@dataclass
class QualityReport:
    symbols_checked: int = 0
    issues: List[Issue] = field(default_factory=list)
    calendar_source: str = ""

    def by_kind(self, kind: str) -> List[Issue]:
        return [i for i in self.issues if i.kind == kind]

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for issue in self.issues:
            out[issue.kind] = out.get(issue.kind, 0) + 1
        return out

    @property
    def ok(self) -> bool:
        return not self.issues

    def text(self, max_per_kind: int = 15) -> str:
        lines = [
            "Data quality report: {} symbols checked (calendar: {})".format(
                self.symbols_checked, self.calendar_source or "n/a"
            )
        ]
        if self.ok:
            lines.append("  No issues found.")
            return "\n".join(lines)
        counts = self.counts()
        lines.append("  Issues: " + ", ".join("{}={}".format(k, v) for k, v in sorted(counts.items())))
        for kind in sorted(counts):
            lines.append("")
            lines.append("[{}]".format(kind))
            items = self.by_kind(kind)
            for issue in items[:max_per_kind]:
                lines.append("  {}: {}".format(issue.symbol, issue.detail))
            if len(items) > max_per_kind:
                lines.append("  ... and {} more".format(len(items) - max_per_kind))
        return "\n".join(lines)


def _dates(index, limit=DEFAULT_MAX_GAP_REPORT) -> List[str]:
    return [pd.Timestamp(d).strftime("%Y-%m-%d") for d in list(index)[:limit]]


def check_frame(
    symbol: str,
    raw: pd.DataFrame,
    calendar: Optional[pd.DatetimeIndex] = None,
    jump_threshold: float = DEFAULT_JUMP_THRESHOLD,
) -> List[Issue]:
    """Checks that need only one symbol (plus an optional reference calendar).

    ``raw`` is a frame with a ``date`` column or index and OHLCV columns, not
    yet de-duplicated, so duplicates can be seen.
    """
    issues: List[Issue] = []
    frame = raw.copy()
    if "date" in frame.columns:
        frame = frame.set_index("date")
    frame.index = pd.to_datetime(frame.index)

    dup = frame.index[frame.index.duplicated(keep=False)]
    if len(dup) > 0:
        uniq = dup.unique()
        issues.append(Issue("duplicate_dates", symbol, "{} duplicated dates".format(len(uniq)), _dates(uniq)))
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    if frame.empty:
        return issues

    for col in PRICE_FIELDS:
        if col in frame.columns:
            bad = frame.index[frame[col] <= 0]
            if len(bad) > 0:
                issues.append(
                    Issue("non_positive", symbol, "{} <= 0 on {} days".format(col, len(bad)), _dates(bad))
                )

    close = frame["close"].where(frame["close"] > 0)
    change = close.pct_change(fill_method=None)
    jump_dates = change.index[change.abs() > jump_threshold]
    adj = frame["adj_close"].where(frame["adj_close"] > 0) if "adj_close" in frame.columns else None
    adj_change = adj.pct_change(fill_method=None) if adj is not None else None
    for d in jump_dates:
        extra = ""
        if adj_change is not None and pd.notna(adj_change.get(d)):
            extra = "; adj_close moved {:+.1%}{}".format(
                adj_change[d],
                "" if abs(adj_change[d]) > jump_threshold else " (likely split/bonus in raw close)",
            )
        issues.append(
            Issue("jump", symbol, "close moved {:+.1%} on {:%Y-%m-%d}{}".format(change[d], d, extra), [d.strftime("%Y-%m-%d")])
        )

    if calendar is not None and len(calendar) > 0:
        lo, hi = frame.index.min(), frame.index.max()
        expected = calendar[(calendar >= lo) & (calendar <= hi)]
        missing = expected.difference(frame.index)
        if len(missing) > 0:
            issues.append(
                Issue("gap", symbol, "{} calendar days missing between {:%Y-%m-%d} and {:%Y-%m-%d}".format(len(missing), lo, hi), _dates(missing))
            )
    return issues


def run_quality(
    store: PriceStore,
    symbols: Optional[List[str]] = None,
    index_symbol: str = BENCHMARK_SYMBOL,
    jump_threshold: float = DEFAULT_JUMP_THRESHOLD,
    stale_days: int = DEFAULT_STALE_DAYS,
) -> QualityReport:
    """Run all checks over ``symbols`` (default: everything in the store)."""
    report = QualityReport()
    all_symbols = store.symbols()
    targets = [s for s in (symbols if symbols is not None else all_symbols) if s in all_symbols]
    report.symbols_checked = len(targets)
    if not targets:
        report.calendar_source = "none"
        return report

    # Reference trading calendar: the index series if present, else the union.
    calendar = None
    if index_symbol in all_symbols:
        calendar = store.read(index_symbol).index
        report.calendar_source = index_symbol
    else:
        union = None
        for sym in all_symbols:
            idx = store.read(sym).index
            union = idx if union is None else union.union(idx)
        calendar = union
        report.calendar_source = "union of stored dates"

    newest = None
    last_dates = {}
    for sym in targets:
        raw = pd.read_parquet(store._file(sym))  # raw read keeps duplicates visible
        report.issues.extend(check_frame(sym, raw, calendar, jump_threshold))
        idx = pd.to_datetime(raw["date"]) if "date" in raw.columns else pd.to_datetime(raw.index)
        if len(idx):
            last_dates[sym] = idx.max()
    if calendar is not None and len(calendar):
        newest = calendar.max()
    elif last_dates:
        newest = max(last_dates.values())
    if newest is not None:
        for sym, last in last_dates.items():
            behind = (newest - last).days
            if behind > stale_days:
                report.issues.append(
                    Issue("stale", sym, "last date {:%Y-%m-%d} is {} days behind {:%Y-%m-%d}".format(last, behind, newest), [last.strftime("%Y-%m-%d")])
                )
    return report
