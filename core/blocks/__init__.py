"""Reusable signal, filter, regime and exit blocks, looked up by name.

Importing this package registers every block. Public API::

    from core import blocks
    blocks.get_block("dma_gate")(close, as_of, period=200)   # validates params
    blocks.describe()                                         # names, kinds, params, defaults
    blocks.validate_spec({"block": "hard_stop", "params": {"sl_pct": 0.1}}, "exit")
    blocks.evaluate_universe(closes, as_of, ...)              # per-stock table + regime
"""

from .base import (  # noqa: F401
    BEAR,
    BULL,
    KINDS,
    Block,
    ExitContext,
    FilterResult,
    Param,
    define_block,
    describe,
    get_block,
    list_blocks,
    parse_spec,
    register,
    validate_spec,
)
from .filters import dma_gate, monthly_rsi_gate, near_high_gate  # noqa: F401
from .score import momentum_score  # noqa: F401
from .regime import regime_filter  # noqa: F401
from .exits import (  # noqa: F401
    DEFAULT_EXIT_ORDER,
    first_exit,
    hard_stop,
    rank_rotation,
    regime_exit,
    trailing_stop,
)
from .ranking import exit_rank, rank_table  # noqa: F401
from .evaluate import Evaluation, evaluate_universe  # noqa: F401
