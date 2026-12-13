"""Block interface, registry and parameter validation.

A *block* is a pure function plus metadata (name, kind, parameters with defaults).
Blocks never read files, the network or global state, so backtest and suggest modes
share exactly the same code.

Kinds and call signatures (inputs are positional, parameters are keyword arguments):

    score         block(close, as_of, **params)      -> float (NaN = not scored)
    entry_filter  block(close, as_of, **params)      -> FilterResult(passed, value)
    regime        block(index_close, as_of, **params)-> "BULL" | "BEAR"
    exit          block(ctx, **params)               -> bool (True = sell)

``close`` is a pandas Series of closes indexed by date. Blocks only look at rows with
date <= ``as_of`` (they slice themselves), so future rows can never leak in.

Calling a block (``block(...)``) validates the parameters first: unknown names and
missing required names raise ``ValueError``; defaults are filled in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

KINDS: Tuple[str, ...] = ("score", "entry_filter", "regime", "exit")

BULL = "BULL"
BEAR = "BEAR"


class _Required:
    """Sentinel: a parameter with no default."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "<required>"


REQUIRED = _Required()


class FilterResult(NamedTuple):
    """Outcome of an entry filter: pass/fail plus the measured value (NaN if unavailable)."""

    passed: bool
    value: float


@dataclass(frozen=True)
class ExitContext:
    """Everything an exit block may look at for one held position.

    ``peak_price`` must already be ratcheted with today's price (V1 step 3 runs before
    the exit checks). ``exit_rank`` is the rank used by rotation (see
    ``core.blocks.ranking.exit_rank``); ``None`` means the stock is not in the ranking.
    """

    price: float
    entry_price: float
    peak_price: float
    regime: str = BULL
    exit_rank: Optional[int] = None


@dataclass(frozen=True)
class Param:
    name: str
    default: Any = REQUIRED
    doc: str = ""
    check: Optional[Callable[[Any], None]] = None  # raises ValueError on a bad value

    @property
    def required(self) -> bool:
        return self.default is REQUIRED


@dataclass(frozen=True)
class Block:
    name: str
    kind: str
    func: Callable[..., Any]
    params: Tuple[Param, ...] = ()
    doc: str = ""
    reason: Optional[str] = None  # exit blocks: label recorded in the trade log
    cross_check: Optional[Callable[[Dict[str, Any]], None]] = None  # whole-dict validation

    def resolve(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Validate ``params`` and return the full dict with defaults filled in."""
        given = dict(params or {})
        known = {p.name: p for p in self.params}
        unknown = sorted(set(given) - set(known))
        if unknown:
            raise ValueError(
                f"block '{self.name}': unknown parameter(s) {unknown}; "
                f"valid parameters are {sorted(known)}"
            )
        missing = sorted(p.name for p in self.params if p.required and p.name not in given)
        if missing:
            raise ValueError(f"block '{self.name}': missing required parameter(s) {missing}")
        resolved: Dict[str, Any] = {}
        for p in self.params:
            value = given[p.name] if p.name in given else p.default
            if p.check is not None:
                try:
                    p.check(value)
                except ValueError as exc:
                    raise ValueError(
                        f"block '{self.name}': parameter '{p.name}' = {value!r}: {exc}"
                    ) from None
            resolved[p.name] = value
        if self.cross_check is not None:
            try:
                self.cross_check(resolved)
            except ValueError as exc:
                raise ValueError(f"block '{self.name}': {exc}") from None
        return resolved

    def __call__(self, *inputs: Any, **params: Any) -> Any:
        return self.func(*inputs, **self.resolve(params))

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "doc": self.doc,
            "reason": self.reason,
            "params": [
                {
                    "name": p.name,
                    "default": None if p.required else _plain(p.default),
                    "required": p.required,
                    "doc": p.doc,
                }
                for p in self.params
            ],
        }


def _plain(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


# --------------------------------------------------------------------------- registry
_REGISTRY: Dict[str, Block] = {}


def register(block: Block) -> Block:
    if block.kind not in KINDS:
        raise ValueError(f"block '{block.name}': unknown kind '{block.kind}'; valid kinds are {list(KINDS)}")
    if block.name in _REGISTRY:
        raise ValueError(f"block '{block.name}' is already registered")
    _REGISTRY[block.name] = block
    return block


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)


def define_block(
    name: str,
    kind: str,
    params: Sequence[Param] = (),
    doc: Optional[str] = None,
    reason: Optional[str] = None,
    cross_check: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Callable[[Callable[..., Any]], "Block"]:
    """Decorator that registers the function as a block and returns the ``Block``.

    The returned ``Block`` is callable and validates parameters (filling defaults)
    on every call.
    """

    def deco(func: Callable[..., Any]) -> "Block":
        text = doc if doc is not None else (func.__doc__ or "").strip().split("\n\n")[0]
        return register(
            Block(name, kind, func, tuple(params), " ".join(text.split()), reason, cross_check)
        )

    return deco


def get_block(name: str, kind: Optional[str] = None) -> Block:
    """Look a block up by name; ``ValueError`` if unknown or (optionally) of the wrong kind."""
    if name not in _REGISTRY:
        raise ValueError(f"unknown block '{name}'; registered blocks are {sorted(_REGISTRY)}")
    block = _REGISTRY[name]
    if kind is not None and block.kind != kind:
        raise ValueError(f"block '{name}' is a '{block.kind}' block, expected '{kind}'")
    return block


def list_blocks(kind: Optional[str] = None) -> List[str]:
    if kind is not None and kind not in KINDS:
        raise ValueError(f"unknown kind '{kind}'; valid kinds are {list(KINDS)}")
    return sorted(n for n, b in _REGISTRY.items() if kind is None or b.kind == kind)


def describe(kind: Optional[str] = None) -> List[Dict[str, Any]]:
    """Name, kind, params and defaults of every registered block (ordered by kind, name)."""
    blocks = [_REGISTRY[n] for n in list_blocks(kind)]
    blocks.sort(key=lambda b: (KINDS.index(b.kind), b.name))
    return [b.describe() for b in blocks]


def validate_spec(spec: Any, kind: Optional[str] = None) -> Tuple[Block, Dict[str, Any]]:
    """Validate a strategy block reference and return ``(block, resolved_params)``.

    ``spec`` is a block name, ``(name, params)``, or ``{"block": name, "params": {...}}``.
    """
    name, params = parse_spec(spec)
    block = get_block(name, kind)
    return block, block.resolve(params)


def parse_spec(spec: Any) -> Tuple[str, Dict[str, Any]]:
    if isinstance(spec, str):
        return spec, {}
    if isinstance(spec, dict):
        extra = set(spec) - {"block", "params"}
        if "block" not in spec or extra:
            raise ValueError(f"block spec {spec!r} must have key 'block' and optional 'params'")
        return spec["block"], dict(spec.get("params") or {})
    if isinstance(spec, (tuple, list)) and len(spec) == 2 and isinstance(spec[0], str):
        return spec[0], dict(spec[1] or {})
    raise ValueError(f"cannot read block spec {spec!r}")


# --------------------------------------------------------------------------- validators
def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def positive_int(x: Any) -> None:
    if not isinstance(x, int) or isinstance(x, bool) or x < 1:
        raise ValueError("must be an integer >= 1")


def positive_number(x: Any) -> None:
    if not _is_number(x) or x <= 0:
        raise ValueError("must be a number > 0")


def fraction(x: Any) -> None:
    """0 < x < 1 (a percentage expressed as a fraction, e.g. 0.15 for 15%)."""
    if not _is_number(x) or not 0 < x < 1:
        raise ValueError("must be a number strictly between 0 and 1 (e.g. 0.15 for 15%)")


def rsi_level(x: Any) -> None:
    if not _is_number(x) or not 0 <= x <= 100:
        raise ValueError("must be a number between 0 and 100")


def boolean(x: Any) -> None:
    if not isinstance(x, bool):
        raise ValueError("must be true or false")


def nonempty_str(x: Any) -> None:
    if not isinstance(x, str) or not x.strip():
        raise ValueError("must be a non-empty string")


def int_list(x: Any) -> None:
    if not isinstance(x, (list, tuple)) or not x:
        raise ValueError("must be a non-empty list of integers >= 1")
    for v in x:
        positive_int(v)


def number_list(x: Any) -> None:
    if not isinstance(x, (list, tuple)) or not x or not all(_is_number(v) for v in x):
        raise ValueError("must be a non-empty list of numbers")
