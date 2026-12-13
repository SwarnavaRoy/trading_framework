"""Single place that resolves filesystem paths for the framework.

Every path is derived from the framework root (the folder that contains
``run.py``). No other module should build paths from the root itself; they
should call the helpers below. This keeps the folder portable: copy or zip
``trading_framework/`` to another system and it works unchanged.

The data-layer helpers take an optional ``base`` folder (default: ``data/``)
so tests can point the store at a temporary folder.
"""

from pathlib import Path

# core/paths.py -> core/ -> framework root
_ROOT = Path(__file__).resolve().parent.parent


def root_dir() -> Path:
    """Framework root (the folder containing run.py)."""
    return _ROOT


def data_dir() -> Path:
    """Parquet price store and universe snapshots."""
    return _ROOT / "data"


def holdings_dir() -> Path:
    """Folder with actual positions, one CSV per strategy."""
    return _ROOT / "holdings"


def holdings_file(strategy_name: str) -> Path:
    """Holdings CSV for a strategy: holdings/<strategy_name>.csv."""
    return holdings_dir() / f"{strategy_name}.csv"


def runs_dir() -> Path:
    """Folder for run outputs."""
    return _ROOT / "runs"


def run_dir(strategy_name: str, timestamp: str) -> Path:
    """Output folder for one run: runs/<strategy>_<timestamp>/ (not created here)."""
    return runs_dir() / f"{strategy_name}_{timestamp}"


def strategies_dir() -> Path:
    """Folder holding one sub-folder per strategy."""
    return _ROOT / "strategies"


def strategy_dir(strategy_name: str) -> Path:
    """Folder of a single strategy."""
    return strategies_dir() / strategy_name


def tests_dir() -> Path:
    """Unit test folder."""
    return _ROOT / "tests"


def secrets_file() -> Path:
    """Optional git-ignored file with notification credentials (.env)."""
    return _ROOT / ".env"


# ---------------------------------------------------------- data layer ---

def _base(base=None) -> Path:
    return Path(base) if base is not None else data_dir()


def prices_dir(base=None) -> Path:
    """One Parquet file per symbol: data/prices/<symbol>.parquet."""
    return _base(base) / "prices"


def metadata_file(base=None) -> Path:
    """Store metadata JSON: data/metadata.json."""
    return _base(base) / "metadata.json"


def universe_dir(base=None) -> Path:
    """Dated universe snapshots: data/universe/."""
    return _base(base) / "universe"


def nifty500_snapshot_file(date_str: str, base=None) -> Path:
    """Dated Nifty 500 list: data/universe/nifty500_YYYY-MM-DD.csv."""
    return universe_dir(base) / f"nifty500_{date_str}.csv"


def universe_cache_file(base=None) -> Path:
    """Last successfully downloaded raw NSE list (fallback when NSE is down)."""
    return universe_dir(base) / "nifty500_cache.csv"
