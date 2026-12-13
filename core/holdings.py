"""Actual positions and cash, stored as plain files the user can read and edit.

Files for a strategy ``<name>`` (all next to each other, default folder ``holdings/``):

* ``<name>.csv``          positions. Header: ``symbol,quantity,entry_price,entry_date,peak_price,notes``
                          (``notes`` is optional free text). Dates are ``YYYY-MM-DD``. One row per
                          open position, whole-share quantities.
* ``<name>_cash.json``    cash sidecar (kept out of the CSV so the CSV stays a clean one-row-per-symbol
                          table): ``{"cash": 123456.78, "currency": "INR", "updated_at": "..."}``.
* ``<name>_journal.csv``  append-only trade log written by ``core.record`` (see there).
* ``backups/``            a timestamped copy of the previous CSV / cash file, made before each update.

The sidecar and journal paths are derived from the CSV path (same folder, same stem), so a custom
``--holdings PATH`` works the same way as the default.

Validation (``HoldingsError``, a ``ValueError``): duplicate symbols, non-positive or non-integer
quantity, non-positive or non-finite prices, bad dates, ``peak_price < entry_price``, missing
columns. Writes are atomic: the new content goes to a temporary file in the same folder, which is
then renamed over the target (``os.replace``), so a crash never leaves a half-written file.

The engine structure is ``{symbol: core.engine.Holding}``; ``load_holdings`` returns exactly that,
and ``to_engine_holdings`` / ``from_engine_holdings`` normalise dicts and ``Holding`` objects.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import pandas as pd

from core import paths
from core.engine import Holding

HOLDINGS_COLUMNS = ["symbol", "quantity", "entry_price", "entry_date", "peak_price", "notes"]
REQUIRED_COLUMNS = ["symbol", "quantity", "entry_price", "entry_date", "peak_price"]
_ALIASES = {"qty": "quantity", "shares": "quantity", "entry": "entry_price", "peak": "peak_price",
            "date": "entry_date", "note": "notes"}
CURRENCY = "INR"

PathLike = Union[str, Path]


class HoldingsError(ValueError):
    """The holdings, cash or journal file is invalid or the requested change is not allowed."""


# ------------------------------------------------------------------ paths ---

def default_path(strategy_name: str) -> Path:
    """``holdings/<strategy>.csv`` (via ``core.paths``)."""
    return paths.holdings_file(strategy_name)


def resolve_path(strategy_name: str, path: Optional[PathLike] = None) -> Path:
    return Path(path) if path is not None else default_path(strategy_name)


def cash_path(holdings_path: PathLike) -> Path:
    p = Path(holdings_path)
    return p.with_name(f"{p.stem}_cash.json")


def journal_path(holdings_path: PathLike) -> Path:
    p = Path(holdings_path)
    return p.with_name(f"{p.stem}_journal.csv")


def backup_dir(holdings_path: PathLike) -> Path:
    return Path(holdings_path).parent / "backups"


# ----------------------------------------------------------- file helpers ---

def atomic_write_text(path: PathLike, text: str) -> None:
    """Write ``text`` to ``path`` via a temp file in the same folder + ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def backup_file(path: PathLike) -> Optional[Path]:
    """Copy ``path`` to ``backups/<name>.<timestamp>.bak`` next to it; ``None`` if it does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    folder = backup_dir(path)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = folder / f"{path.name}.{stamp}.bak"
    n = 1
    while target.exists():
        target = folder / f"{path.name}.{stamp}_{n}.bak"
        n += 1
    shutil.copy2(path, target)
    return target


def _num(raw: Any, what: str, row: int) -> float:
    try:
        val = float(str(raw).strip().replace(",", ""))
    except (TypeError, ValueError):
        raise HoldingsError(f"row {row}: {what} {raw!r} is not a number") from None
    if not math.isfinite(val):
        raise HoldingsError(f"row {row}: {what} {raw!r} is not finite")
    return val


def parse_date(raw: Any, what: str = "date", row: Optional[int] = None) -> pd.Timestamp:
    """Strict ``YYYY-MM-DD`` (a trailing time part is ignored)."""
    where = f"row {row}: " if row is not None else ""
    text = str(raw).strip()
    try:
        return pd.Timestamp(datetime.strptime(text[:10], "%Y-%m-%d"))
    except ValueError:
        raise HoldingsError(f"{where}{what} {raw!r} is not a valid YYYY-MM-DD date") from None


# --------------------------------------------------------------- positions ---

def validate_positions(positions: Mapping[str, Any]) -> Dict[str, Holding]:
    """Normalise to ``{symbol: Holding}`` and validate values (see module docstring)."""
    out: Dict[str, Holding] = {}
    for sym, raw in positions.items():
        sym = str(sym).strip()
        if not sym:
            raise HoldingsError("empty symbol")
        if sym in out:
            raise HoldingsError(f"duplicate symbol {sym!r}")
        if isinstance(raw, Holding):
            h = raw
        else:
            missing = [k for k in ("qty", "entry_price", "entry_date", "peak_price") if k not in raw]
            if missing:
                raise HoldingsError(f"{sym}: missing key(s) {missing}")
            h = Holding(int(raw["qty"]), float(raw["entry_price"]), pd.Timestamp(raw["entry_date"]),
                        float(raw["peak_price"]), float(raw.get("entry_score", float("nan"))),
                        raw.get("entry_rank"))
        if int(h.qty) != h.qty or h.qty <= 0:
            raise HoldingsError(f"{sym}: quantity must be a positive whole number, got {h.qty!r}")
        for what, v in (("entry_price", h.entry_price), ("peak_price", h.peak_price)):
            if not (math.isfinite(v) and v > 0):
                raise HoldingsError(f"{sym}: {what} must be positive, got {v!r}")
        if pd.isna(h.entry_date):
            raise HoldingsError(f"{sym}: bad entry_date")
        if h.peak_price < h.entry_price - 1e-9:
            raise HoldingsError(
                f"{sym}: peak_price {h.peak_price} is below entry_price {h.entry_price} "
                "(the peak starts at the entry price; fix the file)"
            )
        out[sym] = Holding(int(h.qty), float(h.entry_price), pd.Timestamp(h.entry_date).normalize(),
                           float(h.peak_price), h.entry_score, h.entry_rank)
    return out


def to_engine_holdings(positions: Mapping[str, Any]) -> Dict[str, Holding]:
    """Positions in the structure ``core.engine.evaluate`` takes (validated copy)."""
    return validate_positions(positions)


def from_engine_holdings(holdings: Mapping[str, Any]) -> Dict[str, Holding]:
    """Engine holdings (``Holding`` or dict) back to validated positions (same structure)."""
    return validate_positions(holdings)


def parse_holdings_csv(text: str) -> Tuple[Dict[str, Holding], Dict[str, str]]:
    """Parse and validate holdings CSV text -> ``(positions, notes)``."""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if reader.fieldnames is None:
        raise HoldingsError("holdings file is empty (expected a header row)")
    names = {}
    for raw in reader.fieldnames:
        key = (raw or "").strip().lower()
        names[raw] = _ALIASES.get(key, key)
    missing = [c for c in REQUIRED_COLUMNS if c not in names.values()]
    if missing:
        raise HoldingsError(f"holdings file is missing column(s): {', '.join(missing)}")

    positions: Dict[str, Holding] = {}
    notes: Dict[str, str] = {}
    for i, rec in enumerate(reader, start=2):  # header is row 1
        row = {names[k]: (v or "").strip() for k, v in rec.items() if k in names}
        if not any(row.values()):
            continue
        sym = row.get("symbol", "")
        if not sym:
            raise HoldingsError(f"row {i}: empty symbol")
        if sym in positions:
            raise HoldingsError(f"row {i}: duplicate symbol {sym!r}")
        qty = _num(row["quantity"], "quantity", i)
        entry = _num(row["entry_price"], "entry_price", i)
        peak = _num(row["peak_price"], "peak_price", i)
        if qty != int(qty) or qty <= 0:
            raise HoldingsError(f"row {i}: quantity must be a positive whole number, got {row['quantity']!r}")
        if entry <= 0:
            raise HoldingsError(f"row {i}: entry_price must be positive, got {row['entry_price']!r}")
        if peak <= 0:
            raise HoldingsError(f"row {i}: peak_price must be positive, got {row['peak_price']!r}")
        date = parse_date(row["entry_date"], "entry_date", i)
        if peak < entry - 1e-9:
            raise HoldingsError(f"row {i}: peak_price {peak} is below entry_price {entry} for {sym}")
        positions[sym] = Holding(int(qty), entry, date, peak)
        if row.get("notes"):
            notes[sym] = row["notes"]
    return positions, notes


def read_holdings(path: PathLike) -> Tuple[Dict[str, Holding], Dict[str, str]]:
    """Load and validate a holdings CSV -> ``(positions, notes)``. ``FileNotFoundError`` if missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"holdings file not found: {path}")
    try:
        return parse_holdings_csv(path.read_text(encoding="utf-8"))
    except HoldingsError as exc:
        raise HoldingsError(f"{path.name}: {exc}") from None


def load_holdings(path: PathLike) -> Dict[str, Holding]:
    """Validated ``{symbol: Holding}`` from a holdings CSV (the engine's structure)."""
    return read_holdings(path)[0]


def holdings_csv_text(positions: Mapping[str, Any], notes: Optional[Mapping[str, str]] = None) -> str:
    pos = validate_positions(positions)
    notes = notes or {}
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HOLDINGS_COLUMNS)
    for sym in sorted(pos):
        h = pos[sym]
        w.writerow([sym, h.qty, _fmt_price(h.entry_price), h.entry_date.strftime("%Y-%m-%d"),
                    _fmt_price(h.peak_price), notes.get(sym, "")])
    return buf.getvalue()


def _fmt_price(v: float) -> str:
    return repr(round(float(v), 6))


def save_holdings(path: PathLike, positions: Mapping[str, Any],
                  notes: Optional[Mapping[str, str]] = None, backup: bool = True) -> Optional[Path]:
    """Validate and atomically write ``positions``; the previous file is backed up first.

    Returns the backup path (``None`` when there was nothing to back up or ``backup=False``).
    """
    text = holdings_csv_text(positions, notes)  # validate before touching the disk
    bak = backup_file(path) if backup else None
    atomic_write_text(path, text)
    return bak


# -------------------------------------------------------------------- cash ---

def _check_cash(cash: Any) -> float:
    try:
        val = float(cash)
    except (TypeError, ValueError):
        raise HoldingsError(f"cash {cash!r} is not a number") from None
    if not math.isfinite(val) or val < 0:
        raise HoldingsError(f"cash must be a non-negative number, got {cash!r}")
    return val


def load_cash(holdings_path: PathLike) -> Optional[float]:
    """Cash from the sidecar of ``holdings_path``; ``None`` when the sidecar does not exist."""
    p = cash_path(holdings_path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return _check_cash(data["cash"])
    except (ValueError, KeyError, TypeError) as exc:
        raise HoldingsError(f"{p.name}: invalid cash file ({type(exc).__name__}: {exc})") from None


def save_cash(holdings_path: PathLike, cash: float, backup: bool = True) -> Optional[Path]:
    """Atomically write the cash sidecar (previous one backed up). Returns the backup path."""
    val = _check_cash(cash)
    p = cash_path(holdings_path)
    bak = backup_file(p) if backup else None
    payload = {"cash": round(val, 2), "currency": CURRENCY,
               "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    atomic_write_text(p, json.dumps(payload, indent=2) + "\n")
    return bak


# -------------------------------------------------------------------- init ---

def init_holdings(strategy, path: Optional[PathLike] = None, cash: Optional[float] = None,
                  force: bool = False) -> Path:
    """Create an empty holdings file plus a cash sidecar (default: ``strategy.capital.initial_capital``).

    Refuses to overwrite an existing holdings file or cash file unless ``force`` is set (then
    both are backed up first). The user edits the files afterwards.
    """
    target = resolve_path(strategy.name, path)
    cpath = cash_path(target)
    if (target.exists() or cpath.exists()) and not force:
        raise HoldingsError(f"{target.name} or its cash file already exists; use --force to overwrite (a backup is kept)")
    start_cash = float(strategy.capital.initial_capital) if cash is None else _check_cash(cash)
    save_holdings(target, {})
    save_cash(target, start_cash)
    return target


def holdings_summary(positions: Mapping[str, Holding], cash: Optional[float]) -> str:
    """Terminal table of the positions and cash (at entry prices; no market data needed)."""
    lines: List[str] = []
    if not positions:
        lines.append("No open positions.")
    else:
        lines.append(f"{'symbol':<14}{'qty':>8}{'entry':>12}{'entry date':>13}{'peak':>12}{'cost':>14}")
        total = 0.0
        for sym in sorted(positions):
            h = positions[sym]
            cost = h.qty * h.entry_price
            total += cost
            lines.append(f"{sym:<14}{h.qty:>8}{h.entry_price:>12,.2f}{h.entry_date.strftime('%Y-%m-%d'):>13}{h.peak_price:>12,.2f}{cost:>14,.2f}")
        lines.append(f"{'total cost':<47}{total:>27,.2f}")
    lines.append("Cash: " + (f"{cash:,.2f} {CURRENCY}" if cash is not None else "not set (no cash file)"))
    return "\n".join(lines)
