"""Record the trades you ACTUALLY executed, so the next suggestion starts from reality.

Two inputs
----------
* ``fills.csv`` (``load_fills``): header ``symbol,side,quantity,price,date,fees``. ``side`` is BUY or
  SELL (case-insensitive), ``quantity`` a positive whole number, ``price`` the executed price per
  share, ``date`` the execution date ``YYYY-MM-DD``, ``fees`` optional (total charges for that fill,
  default 0). One row per fill; several rows for the same symbol are allowed.
* a saved suggestion folder (``fills_from_suggestion``): applies the BUY / SELL rows of
  ``suggestions.csv`` at the suggested quantities, at prices from an optional price-override CSV
  (``symbol,price``; otherwise the suggestion's reference price, with a warning) on a fill date you give.

Effect (``record_trades``)
--------------------------
* BUY of a new symbol opens a position: ``entry_price = price``, ``entry_date = date``,
  ``peak_price = price``. BUY of a held symbol tops it up (quantity added, entry price averaged by
  quantity, earliest entry date kept, peak = max) with a warning, because the engine never adds to a
  position.
* SELL reduces the quantity (partial sells keep entry price, entry date and peak) or removes the
  position when it reaches zero.
* Cash: BUY subtracts ``qty * price + fees``; SELL adds ``qty * price - fees``. Within one date SELLs
  are applied before BUYs so the proceeds are available.
* Optional peak ratchet (``closes`` + ``peak_as_of``): each remaining position's peak becomes
  ``max(peak, highest close since its entry date up to peak_as_of)``. Off unless asked, because the
  backtest ratchets the peak at signal dates only (``suggest`` ratchets it itself on every run).

Validation: unknown side, non-positive quantity or price, negative fees, bad dates, SELL of a symbol
that is not held, SELL of more than is held, BUY that the cash cannot pay. These REFUSE the whole file
(nothing is written) unless ``force``: then an oversell sells only what is held, a SELL of an unknown
symbol is skipped, a BUY beyond the cash goes through and cash is clamped to 0 (each with a warning).

Journal ``<holdings>_journal.csv`` (append-only; one line per applied fill; never rewritten):
``recorded_at,strategy,date,symbol,side,quantity,price,fees,cash_after,source,source_hash,note``.

Idempotency: ``source_hash`` is the SHA-256 of the fills file bytes (for a suggestion: of
``suggestions.csv`` + the fill date + the price file). If a journal line already has that hash,
recording again raises ``AlreadyRecorded`` unless ``force`` (so applying the same file twice cannot
double-apply). The old holdings and cash files are backed up (``holdings/backups/``) before each update.
The journal is written BEFORE the holdings, so a crash in between makes a re-run refuse instead of
double-apply (use ``--force`` after checking the files).
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from core import holdings as hld
from core.engine import Holding
from core.holdings import HoldingsError, parse_date

JOURNAL_COLUMNS = ["recorded_at", "strategy", "date", "symbol", "side", "quantity", "price", "fees",
                   "cash_after", "source", "source_hash", "note"]
FILL_COLUMNS = ["symbol", "side", "quantity", "price", "date", "fees"]
_FILL_ALIASES = {"qty": "quantity", "shares": "quantity", "fee": "fees", "charges": "fees",
                 "px": "price", "action": "side"}
BUY, SELL = "BUY", "SELL"

PathLike = Union[str, Path]


class RecordError(ValueError):
    """The fills were refused; nothing was written. ``errors`` lists every problem found."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


class AlreadyRecorded(RecordError):
    """The same fills source is already in the journal (idempotency guard)."""


@dataclass(frozen=True)
class Fill:
    symbol: str
    side: str
    quantity: int
    price: float
    date: pd.Timestamp
    fees: float = 0.0


@dataclass
class RecordResult:
    strategy: str
    applied: List[Fill]
    skipped: List[str]
    warnings: List[str]
    positions: Dict[str, Holding]
    cash_before: float
    cash_after: float
    source: str
    source_hash: str
    dry_run: bool = False
    journal_lines: int = 0
    backups: List[Path] = field(default_factory=list)

    def text(self) -> str:
        head = "DRY RUN - nothing written" if self.dry_run else "Recorded"
        lines = [f"{head}: {len(self.applied)} fill(s) for {self.strategy} from {self.source}",
                 f"  cash {self.cash_before:,.2f} -> {self.cash_after:,.2f}; {len(self.positions)} open position(s)"]
        for f in self.applied:
            lines.append(f"  {f.date:%Y-%m-%d} {f.side:<4} {f.symbol:<12} x{f.quantity} @ {f.price:,.2f} fees {f.fees:,.2f}")
        lines.extend(f"  skipped: {s}" for s in self.skipped)
        lines.extend(f"  warning: {w}" for w in self.warnings)
        return "\n".join(lines)


# ----------------------------------------------------------------- inputs ---

def file_sha256(*parts: Union[PathLike, bytes]) -> str:
    h = hashlib.sha256()
    for item in parts:
        h.update(item if isinstance(item, bytes) else Path(item).read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def parse_fills(text: str) -> List[Fill]:
    """Parse fills CSV text; ``RecordError`` lists every bad row."""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if reader.fieldnames is None:
        raise RecordError(["fills file is empty (expected a header row)"])
    names = {raw: _FILL_ALIASES.get((raw or "").strip().lower(), (raw or "").strip().lower()) for raw in reader.fieldnames}
    missing = [c for c in FILL_COLUMNS[:5] if c not in names.values()]
    if missing:
        raise RecordError([f"fills file is missing column(s): {', '.join(missing)}"])
    fills: List[Fill] = []
    errors: List[str] = []
    for i, rec in enumerate(reader, start=2):
        row = {names[k]: (v or "").strip() for k, v in rec.items() if k in names}
        if not any(row.values()):
            continue
        try:
            fills.append(_parse_fill_row(row, i))
        except (ValueError, HoldingsError) as exc:
            errors.append(str(exc))
    if errors:
        raise RecordError(errors)
    if not fills:
        raise RecordError(["fills file has no rows"])
    return fills


def _parse_fill_row(row: Dict[str, str], i: int) -> Fill:
    sym = row.get("symbol", "")
    if not sym:
        raise ValueError(f"row {i}: empty symbol")
    side = row.get("side", "").upper()
    if side not in (BUY, SELL):
        raise ValueError(f"row {i}: side {row.get('side')!r} must be BUY or SELL")

    def num(key: str, default: Optional[float] = None) -> float:
        raw = row.get(key, "")
        if raw == "" and default is not None:
            return default
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            raise ValueError(f"row {i}: {key} {raw!r} is not a number") from None
        if not math.isfinite(val):
            raise ValueError(f"row {i}: {key} {raw!r} is not finite")
        return val

    qty = num("quantity")
    price = num("price")
    fees = num("fees", 0.0)
    if qty <= 0 or qty != int(qty):
        raise ValueError(f"row {i}: quantity must be a positive whole number, got {row.get('quantity')!r}")
    if price <= 0:
        raise ValueError(f"row {i}: price must be positive, got {row.get('price')!r}")
    if fees < 0:
        raise ValueError(f"row {i}: fees must not be negative, got {row.get('fees')!r}")
    date = parse_date(row.get("date", ""), "date", i)
    return Fill(sym, side, int(qty), price, date, fees)


def load_fills(path: PathLike) -> Tuple[List[Fill], str]:
    """Read and validate a fills CSV -> ``(fills, sha256_of_the_file)``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"fills file not found: {p}")
    data = p.read_bytes()
    return parse_fills(data.decode("utf-8-sig")), file_sha256(data)


def fills_from_suggestion(suggestion_dir: PathLike, date: Any, prices_path: Optional[PathLike] = None
                          ) -> Tuple[List[Fill], str, List[str]]:
    """Fills that apply a saved suggestion at the suggested quantities -> ``(fills, hash, warnings)``.

    ``date`` is the execution date. ``prices_path`` is a CSV ``symbol,price`` with the prices you really
    got; symbols it lacks (or all of them, without the file) use the suggestion's reference price.
    """
    folder = Path(suggestion_dir)
    sfile = folder / "suggestions.csv"
    if not sfile.is_file():
        raise FileNotFoundError(f"no suggestions.csv in {folder.name}")
    fill_date = parse_date(date, "fill date")
    frame = pd.read_csv(sfile)
    override: Dict[str, float] = {}
    parts: List[Union[PathLike, bytes]] = [sfile, str(fill_date.date()).encode()]
    if prices_path is not None:
        pf = Path(prices_path)
        if not pf.is_file():
            raise FileNotFoundError(f"price override file not found: {pf}")
        pframe = pd.read_csv(pf)
        pframe.columns = [str(c).strip().lower() for c in pframe.columns]
        if not {"symbol", "price"} <= set(pframe.columns):
            raise RecordError(["price override file needs columns: symbol, price"])
        override = {str(r.symbol).strip(): float(r.price) for r in pframe.itertuples(index=False)}
        parts.append(pf)
    warnings: List[str] = []
    fills: List[Fill] = []
    for r in frame.itertuples(index=False):
        if r.action not in (BUY, SELL):
            continue
        if pd.isna(r.qty) or int(r.qty) < 1:
            warnings.append(f"{r.symbol}: suggestion has no quantity; skipped")
            continue
        if r.symbol in override:
            price = override[r.symbol]
        else:
            price = float(r.ref_price)
            warnings.append(f"{r.symbol}: no override price; used the suggestion reference price {price:,.2f}")
        if price <= 0:
            raise RecordError([f"{r.symbol}: price must be positive"])
        fills.append(Fill(str(r.symbol), str(r.action), int(r.qty), price, fill_date, 0.0))
    if not fills:
        raise RecordError(["the suggestion has no BUY or SELL rows to apply"])
    return fills, file_sha256(*parts), warnings


# ---------------------------------------------------------------- journal ---

def read_journal(holdings_path: PathLike) -> pd.DataFrame:
    p = hld.journal_path(holdings_path)
    if not p.is_file():
        return pd.DataFrame(columns=JOURNAL_COLUMNS)
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def _append_journal(holdings_path: PathLike, rows: List[List[Any]]) -> None:
    p = hld.journal_path(holdings_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new_file = not p.exists() or p.stat().st_size == 0
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if new_file:
        w.writerow(JOURNAL_COLUMNS)
    w.writerows(rows)
    with open(p, "a", encoding="utf-8", newline="") as fh:  # append only; earlier lines are never touched
        fh.write(buf.getvalue())
        fh.flush()


# ----------------------------------------------------------------- record ---

def record_trades(
    strategy_name: str,
    fills: Sequence[Fill],
    holdings_path: Optional[PathLike] = None,
    source: str = "fills",
    source_hash: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
    closes: Optional[pd.DataFrame] = None,
    peak_as_of: Any = None,
    now: Optional[datetime] = None,
    extra_warnings: Sequence[str] = (),
) -> RecordResult:
    """Apply ``fills`` to the holdings + cash files (see module docstring). Raises ``RecordError``."""
    path = hld.resolve_path(strategy_name, holdings_path)
    if not path.is_file():
        raise RecordError([f"holdings file not found: {path.name} (run 'holdings init {strategy_name}' first)"])
    cash0 = hld.load_cash(path)
    if cash0 is None:
        raise RecordError([f"cash file {hld.cash_path(path).name} not found; run 'holdings init' or create it"])
    positions, notes = hld.read_holdings(path)

    if source_hash is None:
        source_hash = hashlib.sha256(
            repr([(f.symbol, f.side, f.quantity, f.price, str(f.date), f.fees) for f in fills]).encode()
        ).hexdigest()
    if not force:
        journal = read_journal(path)
        if len(journal) and (journal["source_hash"] == source_hash).any():
            raise AlreadyRecorded([f"these fills were already recorded (source hash {source_hash[:12]}); use --force to apply again"])

    order = sorted(enumerate(fills), key=lambda t: (t[1].date, 0 if t[1].side == SELL else 1, t[0]))
    errors: List[str] = []
    warnings: List[str] = list(extra_warnings)
    skipped: List[str] = []
    applied: List[Fill] = []
    row_notes: List[str] = []
    cash = float(cash0)
    work = dict(positions)

    for _, f in order:
        tag = f"{f.date:%Y-%m-%d} {f.side} {f.symbol}"
        note = ""
        qty = f.quantity
        held = work.get(f.symbol)
        if f.side == SELL:
            if held is None:
                msg = f"{tag}: SELL of a symbol that is not held"
                if not force:
                    errors.append(msg)
                else:
                    skipped.append(msg + " (skipped, --force)")
                continue
            if qty > held.qty:
                msg = f"{tag}: SELL {qty} but only {held.qty} held"
                if not force:
                    errors.append(msg)
                    continue
                warnings.append(msg + f"; selling {held.qty} (--force)")
                note = f"oversell clamped {qty}->{held.qty}"
                qty = held.qty
            cash += qty * f.price - f.fees
            if qty == held.qty:
                del work[f.symbol]
            else:
                work[f.symbol] = Holding(held.qty - qty, held.entry_price, held.entry_date, held.peak_price,
                                         held.entry_score, held.entry_rank)
        else:
            outlay = qty * f.price + f.fees
            short = outlay > cash + 1e-9
            if short:
                msg = f"{tag}: BUY needs {outlay:,.2f} but cash is {cash:,.2f}"
                if not force:
                    errors.append(msg)
                    continue
                warnings.append(msg + "; applied anyway, cash clamped to 0 (--force)")
                note = "insufficient cash (forced)"
            cash = 0.0 if short else cash - outlay
            if held is None:
                work[f.symbol] = Holding(qty, f.price, f.date, f.price)
            else:
                total = held.qty + qty
                avg = (held.qty * held.entry_price + qty * f.price) / total
                work[f.symbol] = Holding(total, avg, min(held.entry_date, f.date), max(held.peak_price, f.price, avg),
                                         held.entry_score, held.entry_rank)
                warnings.append(f"{tag}: top-up of a held position; entry price averaged to {avg:,.2f}")
                note = (note + "; " if note else "") + "top-up"
        applied.append(Fill(f.symbol, f.side, qty, f.price, f.date, f.fees))
        row_notes.append(note)

    if errors:
        raise RecordError(errors)

    if closes is not None and peak_as_of is not None:
        asof = pd.Timestamp(peak_as_of).normalize()
        for sym, h in list(work.items()):
            if sym in closes.columns:
                col = closes[sym].dropna()
                col = col[(col.index >= h.entry_date) & (col.index <= asof)]
                if len(col) and float(col.max()) > h.peak_price:
                    work[sym] = Holding(h.qty, h.entry_price, h.entry_date, float(col.max()), h.entry_score, h.entry_rank)

    final = hld.validate_positions(work)
    result = RecordResult(
        strategy=strategy_name, applied=applied, skipped=skipped, warnings=warnings, positions=final,
        cash_before=float(cash0), cash_after=round(cash, 2), source=source, source_hash=source_hash,
        dry_run=dry_run,
    )
    if dry_run:
        return result

    # Journal first: if anything later fails, a re-run is refused by the hash guard instead of double-applying.
    stamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    running = float(cash0)
    rows: List[List[Any]] = []
    for f, note in zip(applied, row_notes):
        running += (f.quantity * f.price - f.fees) if f.side == SELL else -(f.quantity * f.price + f.fees)
        rows.append([stamp, strategy_name, f"{f.date:%Y-%m-%d}", f.symbol, f.side, f.quantity,
                     repr(round(f.price, 6)), repr(round(f.fees, 6)), f"{max(running, 0.0):.2f}",
                     source, source_hash, note])
    _append_journal(path, rows)
    result.journal_lines = len(rows)
    bak_h = hld.save_holdings(path, final, {s: n for s, n in notes.items() if s in final})
    bak_c = hld.save_cash(path, result.cash_after)
    result.backups = [b for b in (bak_h, bak_c) if b is not None]
    return result
