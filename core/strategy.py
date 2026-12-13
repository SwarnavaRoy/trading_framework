"""Strategy definition, loader, validator and overrides.

Loads and validates ``strategies/<name>/strategy.yaml`` into an immutable
``Strategy`` dataclass. Reusable signal, filter and exit blocks are validated
against the block registry in ``core.blocks``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import yaml

from core import paths
from core.blocks import base as block_base
from core.schedule import VALID_FREQUENCIES, parse_weekday


class StrategyValidationError(ValueError):
    """Raised when strategy YAML fails validation with a clear path to the problem."""


@dataclass(frozen=True)
class BlockSpec:
    """A validated block reference with its resolved parameters."""

    name: str
    params: Dict[str, Any]


@dataclass(frozen=True)
class ScheduleConfig:
    """Schedule configuration for rebalancing frequency and timing."""

    frequency: str
    weekday: Optional[int] = None
    anchor: Optional[str] = None


@dataclass(frozen=True)
class ExecutionConfig:
    """Execution timing and fill model configuration."""

    signal_on: str = "close"
    fill: str = "next_open"


@dataclass(frozen=True)
class CapitalConfig:
    """Capital, portfolio capacity and position sizing configuration."""

    initial_capital: float = 1_000_000.0
    n_hold: int = 6
    sizing: str = "equal_weight"


@dataclass(frozen=True)
class CostConfig:
    """Cost model parameters (placeholders with 0.0 defaults until Sub-Task 5)."""

    brokerage_pct: float = 0.0
    stt_pct: float = 0.0
    slippage_pct: float = 0.0
    other_pct: float = 0.0


@dataclass(frozen=True)
class RegimeConfig:
    """Market regime gate and action configuration."""

    block: str
    params: Dict[str, Any]
    exit_all: bool = True
    skip_entries: bool = True


@dataclass(frozen=True)
class Strategy:
    """Immutable, validated strategy specification."""

    name: str
    description: str
    universe: Union[str, Tuple[str, ...]]
    benchmark: str
    schedule: ScheduleConfig
    execution: ExecutionConfig
    capital: CapitalConfig
    score: BlockSpec
    entry_filters: Tuple[BlockSpec, ...]
    regime: Optional[RegimeConfig]
    exits: Tuple[BlockSpec, ...]
    costs: CostConfig
    cash_rate: float = 0.05
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    source_path: Optional[Path] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize strategy to a plain dictionary matching the YAML schema."""
        d: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "universe": list(self.universe) if isinstance(self.universe, tuple) else self.universe,
            "benchmark": self.benchmark,
            "schedule": {
                "frequency": self.schedule.frequency,
            },
            "execution": {
                "signal_on": self.execution.signal_on,
                "fill": self.execution.fill,
            },
            "capital": {
                "initial_capital": self.capital.initial_capital,
                "n_hold": self.capital.n_hold,
                "sizing": self.capital.sizing,
            },
            "score": {
                "block": self.score.name,
                "params": dict(self.score.params),
            },
            "entry_filters": [
                {"block": f.name, "params": dict(f.params)} for f in self.entry_filters
            ],
            "exits": [
                {"block": e.name, "params": dict(e.params)} for e in self.exits
            ],
            "costs": {
                "brokerage_pct": self.costs.brokerage_pct,
                "stt_pct": self.costs.stt_pct,
                "slippage_pct": self.costs.slippage_pct,
                "other_pct": self.costs.other_pct,
            },
            "cash_rate": self.cash_rate,
        }
        if self.schedule.weekday is not None:
            d["schedule"]["weekday"] = self.schedule.weekday
        if self.schedule.anchor is not None:
            d["schedule"]["anchor"] = self.schedule.anchor

        if self.regime is not None:
            d["regime"] = {
                "block": self.regime.block,
                "params": dict(self.regime.params),
                "exit_all": self.regime.exit_all,
                "skip_entries": self.regime.skip_entries,
            }
        else:
            d["regime"] = None

        if self.start_date is not None:
            d["start_date"] = self.start_date
        if self.end_date is not None:
            d["end_date"] = self.end_date

        return d

    def with_overrides(self, overrides: Dict[str, Any]) -> "Strategy":
        """Produce a new deep-copied and validated Strategy with dot-notation overrides."""
        return apply_overrides(self, overrides)


ALLOWED_TOP_KEYS = {
    "name",
    "description",
    "universe",
    "benchmark",
    "schedule",
    "execution",
    "capital",
    "score",
    "entry_filters",
    "regime",
    "exits",
    "costs",
    "cash_rate",
    "start_date",
    "end_date",
}

REQUIRED_TOP_KEYS = {
    "name",
    "universe",
    "schedule",
    "capital",
    "score",
    "entry_filters",
    "exits",
}


def _validate_block_spec(
    spec: Any, kind: str, path: str
) -> Tuple[str, Dict[str, Any]]:
    """Helper to validate a block spec using core.blocks.validate_spec."""
    try:
        block_name, raw_params = block_base.parse_spec(spec)
    except ValueError as exc:
        raise StrategyValidationError(f"{path}: {exc}") from None

    try:
        block, resolved_params = block_base.validate_spec(
            {"block": block_name, "params": raw_params}, kind=kind
        )
    except ValueError as exc:
        raise StrategyValidationError(f"{path}.{block_name}: {exc}") from None

    return block.name, resolved_params


def validate_strategy_dict(
    d: Dict[str, Any], source_path: Optional[Path] = None
) -> Strategy:
    """Validate a raw strategy dictionary and return a validated ``Strategy`` dataclass.

    Raises ``StrategyValidationError`` with clear paths if any field is invalid.
    """
    if not isinstance(d, dict):
        raise StrategyValidationError("strategy must be a YAML dictionary/mapping")

    # Check top-level keys
    given_keys = set(d)
    unknown = sorted(given_keys - ALLOWED_TOP_KEYS)
    if unknown:
        raise StrategyValidationError(
            f"unknown top-level key(s) {unknown}; valid keys are {sorted(ALLOWED_TOP_KEYS)}"
        )

    missing = sorted(REQUIRED_TOP_KEYS - given_keys)
    if missing:
        raise StrategyValidationError(
            f"missing required section(s) {missing}"
        )

    # 1. name
    name = d["name"]
    if not isinstance(name, str) or not name.strip():
        raise StrategyValidationError("name: must be a non-empty string")
    name = name.strip()

    # 2. description
    description = d.get("description", "")
    if not isinstance(description, str):
        raise StrategyValidationError("description: must be a string")
    description = description.strip()

    # 3. universe
    universe_val = d["universe"]
    if isinstance(universe_val, str):
        u_str = universe_val.strip().lower()
        if u_str not in ("nifty500", "etf"):
            raise StrategyValidationError(
                f"universe: string universe must be 'nifty500' or 'etf', got '{universe_val}'"
            )
        universe: Union[str, Tuple[str, ...]] = u_str
    elif isinstance(universe_val, (list, tuple)):
        if not universe_val:
            raise StrategyValidationError(
                "universe: explicit symbol list cannot be empty"
            )
        for sym in universe_val:
            if not isinstance(sym, str) or not sym.strip():
                raise StrategyValidationError(
                    f"universe: each symbol must be a non-empty string, got {sym!r}"
                )
        universe = tuple(s.strip().upper() for s in universe_val)
    else:
        raise StrategyValidationError(
            "universe: must be 'nifty500', 'etf', or a list of ticker symbols"
        )

    # 4. benchmark
    benchmark = d.get("benchmark", "^CRSLDX")
    if not isinstance(benchmark, str) or not benchmark.strip():
        raise StrategyValidationError("benchmark: must be a non-empty string")
    benchmark = benchmark.strip()

    # 5. schedule
    sched_val = d["schedule"]
    if not isinstance(sched_val, dict):
        raise StrategyValidationError("schedule: must be a dictionary")
    sched_keys = set(sched_val)
    allowed_sched = {"frequency", "weekday", "anchor"}
    unknown_sched = sorted(sched_keys - allowed_sched)
    if unknown_sched:
        raise StrategyValidationError(
            f"schedule: unknown key(s) {unknown_sched}; valid keys are {sorted(allowed_sched)}"
        )
    if "frequency" not in sched_val:
        raise StrategyValidationError("schedule: missing required key 'frequency'")

    freq_raw = sched_val["frequency"]
    if not isinstance(freq_raw, str) or freq_raw.strip().lower() not in VALID_FREQUENCIES:
        raise StrategyValidationError(
            f"schedule.frequency: invalid frequency '{freq_raw}'; expected one of {VALID_FREQUENCIES}"
        )
    frequency = freq_raw.strip().lower()

    weekday_val = sched_val.get("weekday")
    weekday: Optional[int] = None
    if weekday_val is not None:
        try:
            weekday = parse_weekday(weekday_val)
        except ValueError as exc:
            raise StrategyValidationError(f"schedule.weekday: {exc}") from None

    anchor_val = sched_val.get("anchor")
    anchor: Optional[str] = None
    if anchor_val is not None:
        anchor = str(anchor_val).strip()

    schedule = ScheduleConfig(frequency=frequency, weekday=weekday, anchor=anchor)

    # 6. execution
    exec_val = d.get("execution", {})
    if not isinstance(exec_val, dict):
        raise StrategyValidationError("execution: must be a dictionary")
    allowed_exec = {"signal_on", "fill"}
    unknown_exec = sorted(set(exec_val) - allowed_exec)
    if unknown_exec:
        raise StrategyValidationError(
            f"execution: unknown key(s) {unknown_exec}; valid keys are {sorted(allowed_exec)}"
        )

    signal_on = exec_val.get("signal_on", "close")
    if signal_on != "close":
        raise StrategyValidationError(
            f"execution.signal_on: only 'close' is supported, got '{signal_on}'"
        )

    fill = exec_val.get("fill", "next_open")
    if fill not in ("next_open", "same_close"):
        raise StrategyValidationError(
            f"execution.fill: must be 'next_open' or 'same_close' (parity only), got '{fill}'"
        )

    execution = ExecutionConfig(signal_on=signal_on, fill=fill)

    # 7. capital
    cap_val = d["capital"]
    if not isinstance(cap_val, dict):
        raise StrategyValidationError("capital: must be a dictionary")
    allowed_cap = {"initial_capital", "n_hold", "sizing"}
    unknown_cap = sorted(set(cap_val) - allowed_cap)
    if unknown_cap:
        raise StrategyValidationError(
            f"capital: unknown key(s) {unknown_cap}; valid keys are {sorted(allowed_cap)}"
        )

    init_cap = cap_val.get("initial_capital", 1_000_000.0)
    if not isinstance(init_cap, (int, float)) or isinstance(init_cap, bool) or init_cap <= 0:
        raise StrategyValidationError("capital.initial_capital: must be a positive number")

    n_hold = cap_val.get("n_hold", 6)
    if not isinstance(n_hold, int) or isinstance(n_hold, bool) or n_hold < 1:
        raise StrategyValidationError("capital.n_hold: must be an integer >= 1")

    sizing = cap_val.get("sizing", "equal_weight")
    if sizing != "equal_weight":
        raise StrategyValidationError(
            f"capital.sizing: currently only 'equal_weight' is supported, got '{sizing}'"
        )

    capital = CapitalConfig(
        initial_capital=float(init_cap), n_hold=n_hold, sizing=sizing
    )

    # 8. score
    score_spec = d["score"]
    score_name, score_params = _validate_block_spec(score_spec, kind="score", path="score")
    score = BlockSpec(name=score_name, params=score_params)

    # 9. entry_filters
    filters_val = d["entry_filters"]
    if not isinstance(filters_val, (list, tuple)):
        raise StrategyValidationError("entry_filters: must be a list of block specs")
    entry_filters: List[BlockSpec] = []
    for idx, f_spec in enumerate(filters_val):
        f_name, f_params = _validate_block_spec(
            f_spec, kind="entry_filter", path=f"entry_filters[{idx}]"
        )
        entry_filters.append(BlockSpec(name=f_name, params=f_params))

    # 10. regime (optional)
    regime_val = d.get("regime")
    regime: Optional[RegimeConfig] = None
    if regime_val is not None and regime_val is not False:
        exit_all = True
        skip_entries = True
        if isinstance(regime_val, dict) and (
            "exit_all" in regime_val or "skip_entries" in regime_val
        ):
            exit_all = bool(regime_val.get("exit_all", True))
            skip_entries = bool(regime_val.get("skip_entries", True))
            # extract block/params
            r_spec = {
                "block": regime_val.get("block", "regime_filter"),
                "params": regime_val.get("params", {}),
            }
        else:
            r_spec = regime_val

        r_name, r_params = _validate_block_spec(r_spec, kind="regime", path="regime")
        regime = RegimeConfig(
            block=r_name,
            params=r_params,
            exit_all=exit_all,
            skip_entries=skip_entries,
        )

    # 11. exits
    exits_val = d["exits"]
    if not isinstance(exits_val, (list, tuple)) or not exits_val:
        raise StrategyValidationError("exits: must be a non-empty list of exit block specs")
    exits: List[BlockSpec] = []
    for idx, e_spec in enumerate(exits_val):
        e_name, e_params = _validate_block_spec(
            e_spec, kind="exit", path=f"exits[{idx}]"
        )
        exits.append(BlockSpec(name=e_name, params=e_params))

    # 12. costs
    costs_val = d.get("costs", {})
    if not isinstance(costs_val, dict):
        raise StrategyValidationError("costs: must be a dictionary")
    allowed_costs = {"brokerage_pct", "stt_pct", "slippage_pct", "other_pct"}
    unknown_costs = sorted(set(costs_val) - allowed_costs)
    if unknown_costs:
        raise StrategyValidationError(
            f"costs: unknown key(s) {unknown_costs}; valid keys are {sorted(allowed_costs)}"
        )
    cost_kwargs = {}
    for k in allowed_costs:
        c_val = costs_val.get(k, 0.0)
        if not isinstance(c_val, (int, float)) or isinstance(c_val, bool) or c_val < 0:
            raise StrategyValidationError(f"costs.{k}: must be a number >= 0")
        cost_kwargs[k] = float(c_val)
    costs = CostConfig(**cost_kwargs)

    # 13. cash_rate
    cash_rate_val = d.get("cash_rate", 0.05)
    if not isinstance(cash_rate_val, (int, float)) or isinstance(cash_rate_val, bool) or cash_rate_val < 0:
        raise StrategyValidationError("cash_rate: must be a number >= 0")
    cash_rate = float(cash_rate_val)

    # 14. start_date / end_date
    start_date = d.get("start_date")
    if start_date is not None:
        start_date = str(start_date).strip()
    end_date = d.get("end_date")
    if end_date is not None:
        end_date = str(end_date).strip()

    if start_date and end_date and start_date > end_date:
        raise StrategyValidationError(
            f"start_date '{start_date}' cannot be after end_date '{end_date}'"
        )

    return Strategy(
        name=name,
        description=description,
        universe=universe,
        benchmark=benchmark,
        schedule=schedule,
        execution=execution,
        capital=capital,
        score=score,
        entry_filters=tuple(entry_filters),
        regime=regime,
        exits=tuple(exits),
        costs=costs,
        cash_rate=cash_rate,
        start_date=start_date,
        end_date=end_date,
        source_path=source_path,
    )


def load_strategy(
    name_or_path: Union[str, Path], base: Optional[Union[str, Path]] = None
) -> Strategy:
    """Load and validate a strategy YAML file.

    Parameters
    ----------
    name_or_path : str or Path
        Either a strategy folder name (resolved against ``strategies_dir()`` or ``base``)
        or a direct path to a ``strategy.yaml`` file.
    base : str or Path, optional
        Custom strategies directory root.
    """
    path = Path(name_or_path)

    if path.suffix in (".yaml", ".yml") or path.is_file():
        file_path = path.resolve()
    else:
        root_dir = Path(base) if base is not None else paths.strategies_dir()
        file_path = (root_dir / name_or_path / "strategy.yaml").resolve()

    if not file_path.is_file():
        raise FileNotFoundError(f"strategy file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)

    if raw_data is None:
        raise StrategyValidationError(f"strategy file '{file_path}' is empty")

    return validate_strategy_dict(raw_data, source_path=file_path)


def list_strategies(base: Optional[Union[str, Path]] = None) -> List[str]:
    """List names of all strategy folders containing a ``strategy.yaml`` file.

    Folders whose name starts with ``_`` or ``.`` (for example ``_template``) are skipped.
    """
    root_dir = Path(base) if base is not None else paths.strategies_dir()
    if not root_dir.exists() or not root_dir.is_dir():
        return []

    names: List[str] = []
    for item in root_dir.iterdir():
        if item.name.startswith(("_", ".")):
            continue
        if item.is_dir() and (item / "strategy.yaml").is_file():
            names.append(item.name)

    names.sort()
    return names


def apply_overrides(strategy: Strategy, overrides: Dict[str, Any]) -> Strategy:
    """Return a new deep-copied ``Strategy`` with dot-notation overrides applied."""
    if not overrides:
        return strategy

    data = copy.deepcopy(strategy.to_dict())

    for key, value in overrides.items():
        tokens = key.split(".")
        target = data
        for part in tokens[:-1]:
            if part not in target or not isinstance(target[part], dict):
                target[part] = {}
            target = target[part]
        target[tokens[-1]] = value

    return validate_strategy_dict(data, source_path=strategy.source_path)
