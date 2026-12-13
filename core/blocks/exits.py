"""Exit blocks and the ordered exit check (V1 lines 399-411, V3 step 7).

Exit blocks take an ``ExitContext`` and return True to sell. Stops are evaluated on
rebalance dates only. The V3 priority order is SL -> Trail -> Regime -> Rotation, which
is ``DEFAULT_EXIT_ORDER``; ``first_exit`` honours whatever order the caller supplies.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

from .base import BEAR, ExitContext, Param, define_block, fraction, get_block, parse_spec, positive_int

DEFAULT_EXIT_ORDER: Tuple[str, ...] = ("hard_stop", "trailing_stop", "regime_exit", "rank_rotation")


@define_block(
    "hard_stop",
    "exit",
    reason="SL",
    params=[Param("sl_pct", 0.15, "sell if price <= entry * (1 - sl_pct)", fraction)],
)
def hard_stop(ctx: ExitContext, sl_pct):
    """Hard stop loss relative to the entry price."""
    return bool(ctx.price <= ctx.entry_price * (1.0 - sl_pct))


@define_block(
    "trailing_stop",
    "exit",
    reason="Trail",
    params=[Param("trail_pct", 0.20, "sell if price <= peak * (1 - trail_pct)", fraction)],
)
def trailing_stop(ctx: ExitContext, trail_pct):
    """Trailing stop relative to the (already ratcheted) peak price."""
    return bool(ctx.price <= ctx.peak_price * (1.0 - trail_pct))


@define_block("regime_exit", "exit", reason="Regime")
def regime_exit(ctx: ExitContext):
    """Sell every position while the regime is BEAR."""
    return ctx.regime == BEAR


@define_block(
    "rank_rotation",
    "exit",
    reason="Rotation",
    params=[Param("rank_exit", 6, "sell if exit rank > rank_exit, or the stock is not ranked", positive_int)],
)
def rank_rotation(ctx: ExitContext, rank_exit):
    """Rotation exit. ``ctx.exit_rank`` follows the V1 eligible-pool convention
    (see ``core.blocks.ranking``); ``None`` (not scored) sells."""
    return ctx.exit_rank is None or ctx.exit_rank > rank_exit


def first_exit(ctx: ExitContext, specs: Iterable) -> Optional[str]:
    """Run exit blocks in the given order; return the reason of the first that fires, else None.

    ``specs`` items are block names, ``(name, params)`` or ``{"block":..., "params":...}``.
    """
    for spec in specs:
        name, params = parse_spec(spec)
        block = get_block(name, "exit")
        if block(ctx, **params):
            return block.reason or block.name
    return None
