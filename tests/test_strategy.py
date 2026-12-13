"""Unit tests for core.strategy (Strategy dataclass, loader, validation error paths, overrides, list_strategies)."""

from pathlib import Path
import pytest
import yaml

from core import paths
from core.strategy import (
    CapitalConfig,
    CostConfig,
    ExecutionConfig,
    ScheduleConfig,
    Strategy,
    StrategyValidationError,
    apply_overrides,
    list_strategies,
    load_strategy,
    validate_strategy_dict,
)


@pytest.fixture
def fixture_strategy_path():
    return paths.tests_dir() / "fixtures" / "strategy.yaml"


@pytest.fixture
def valid_strategy_dict(fixture_strategy_path):
    with open(fixture_strategy_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_load_strategy_happy_path(fixture_strategy_path):
    strat = load_strategy(fixture_strategy_path)

    assert isinstance(strat, Strategy)
    assert strat.name == "n500_momentum_v1_base"
    assert strat.universe == "nifty500"
    assert strat.benchmark == "^CRSLDX"
    assert strat.schedule.frequency == "monthly"
    assert strat.execution.signal_on == "close"
    assert strat.execution.fill == "same_close"
    assert strat.capital.initial_capital == 1000000.0
    assert strat.capital.n_hold == 6
    assert strat.capital.sizing == "equal_weight"
    assert strat.score.name == "momentum_score"
    assert list(strat.score.params["lookbacks"]) == [21, 63, 126, 252]
    assert len(strat.entry_filters) == 3
    assert [f.name for f in strat.entry_filters] == [
        "near_high_gate",
        "monthly_rsi_gate",
        "dma_gate",
    ]
    assert strat.regime is None
    assert len(strat.exits) == 3
    assert [e.name for e in strat.exits] == [
        "hard_stop",
        "trailing_stop",
        "rank_rotation",
    ]
    assert strat.costs.brokerage_pct == 0.0
    assert strat.cash_rate == 0.05
    assert strat.start_date == "2014-01-01"
    assert strat.end_date == "2024-12-31"


def test_load_strategy_from_subfolder():
    fixtures_dir = paths.tests_dir() / "fixtures"
    strat = load_strategy("v1_momentum", base=fixtures_dir)
    assert strat.name == "n500_momentum_v1_base"


def test_load_strategy_not_found():
    with pytest.raises(FileNotFoundError, match="strategy file not found"):
        load_strategy("non_existent_strategy_xyz")


def test_validate_unknown_top_level_key(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    d["invalid_extra_key"] = "surprise"
    with pytest.raises(StrategyValidationError, match="unknown top-level key.*invalid_extra_key"):
        validate_strategy_dict(d)


def test_validate_missing_required_section(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    del d["capital"]
    with pytest.raises(StrategyValidationError, match="missing required section.*capital"):
        validate_strategy_dict(d)


def test_validate_bad_name(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    d["name"] = "  "
    with pytest.raises(StrategyValidationError, match="name: must be a non-empty string"):
        validate_strategy_dict(d)


def test_validate_bad_universe(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    d["universe"] = "sp500"
    with pytest.raises(StrategyValidationError, match="universe: string universe must be 'nifty500' or 'etf'"):
        validate_strategy_dict(d)

    d["universe"] = []
    with pytest.raises(StrategyValidationError, match="universe: explicit symbol list cannot be empty"):
        validate_strategy_dict(d)


def test_validate_bad_schedule(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    d["schedule"] = {"frequency": "hourly"}
    with pytest.raises(StrategyValidationError, match="schedule.frequency: invalid frequency 'hourly'"):
        validate_strategy_dict(d)

    d["schedule"] = {"frequency": "weekly", "weekday": "funday"}
    with pytest.raises(StrategyValidationError, match="schedule.weekday: invalid weekday name"):
        validate_strategy_dict(d)


def test_validate_bad_capital_n_hold(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    d["capital"] = {"initial_capital": 1000000.0, "n_hold": 0, "sizing": "equal_weight"}
    with pytest.raises(StrategyValidationError, match="capital.n_hold: must be an integer >= 1"):
        validate_strategy_dict(d)

    d["capital"] = {"initial_capital": -500, "n_hold": 5, "sizing": "equal_weight"}
    with pytest.raises(StrategyValidationError, match="capital.initial_capital: must be a positive number"):
        validate_strategy_dict(d)


def test_validate_unknown_block(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    d["score"] = {"block": "magic_ai_predictor", "params": {}}
    with pytest.raises(StrategyValidationError, match=r"score.*unknown block 'magic_ai_predictor'"):
        validate_strategy_dict(d)


def test_validate_bad_block_parameter(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    # Bad parameter name in exits[2] (rank_rotation)
    d["exits"] = [
        {"block": "hard_stop", "params": {"sl_pct": 0.15}},
        {"block": "trailing_stop", "params": {"trail_pct": 0.20}},
        {"block": "rank_rotation", "params": {"rank_exit": 6, "unknown_param": 123}},
    ]
    with pytest.raises(
        StrategyValidationError,
        match="exits\\[2\\]\\.rank_rotation:.*unknown parameter\\(s\\) \\['unknown_param'\\]",
    ):
        validate_strategy_dict(d)


def test_validate_bad_date_range(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    d["start_date"] = "2024-01-01"
    d["end_date"] = "2020-01-01"
    with pytest.raises(StrategyValidationError, match="start_date.*cannot be after end_date"):
        validate_strategy_dict(d)


def test_validate_regime_block(valid_strategy_dict):
    d = dict(valid_strategy_dict)
    d["regime"] = {
        "block": "regime_filter",
        "params": {"dma_period": 200},
        "exit_all": True,
        "skip_entries": True,
    }
    strat = validate_strategy_dict(d)
    assert strat.regime is not None
    assert strat.regime.block == "regime_filter"
    assert strat.regime.params["dma_period"] == 200
    assert strat.regime.exit_all is True


def test_overrides_produces_new_object_and_leaves_original_untouched(fixture_strategy_path):
    strat = load_strategy(fixture_strategy_path)
    assert strat.capital.n_hold == 6

    # Apply overrides
    modified = apply_overrides(strat, {"capital.n_hold": 10, "costs.slippage_pct": 0.002})

    assert isinstance(modified, Strategy)
    assert modified.capital.n_hold == 10
    assert modified.costs.slippage_pct == 0.002

    # Original is untouched
    assert strat.capital.n_hold == 6
    assert strat.costs.slippage_pct == 0.0


def test_list_strategies_empty_dir(tmp_path):
    # Empty dir (or only .gitkeep) returns []
    (tmp_path / ".gitkeep").touch()
    assert list_strategies(base=tmp_path) == []

    # Dir with a valid strategy folder
    s_dir = tmp_path / "my_strategy"
    s_dir.mkdir()
    (s_dir / "strategy.yaml").write_text("name: test", encoding="utf-8")

    assert list_strategies(base=tmp_path) == ["my_strategy"]


def test_list_strategies_real_strategies_dir():
    # Since Sub-Task 8 strategies/ holds real folders; the exact set is asserted in test_strategy_folders.py.
    names = list_strategies()
    assert "n500_momentum_v1_base" in names
    assert "_template" not in names
