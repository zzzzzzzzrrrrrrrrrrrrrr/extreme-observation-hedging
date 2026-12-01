"""Closing orders and modeled fills from an immutable pre-trade account snapshot."""

from math import isclose, ulp

from .accounting import (
    ExecutionResult,
    Fill,
    Instruction,
    MarketClose,
    Order,
    ReplayPolicy,
    Snapshot,
)

__all__ = ["execute_close", "within_band"]


def within_band(actual: float, target: float, band: float) -> bool:
    """Treat the mathematical boundary as in-band, including floating-point roundoff."""
    distance = abs(target - actual)
    return distance <= band or isclose(distance, band, rel_tol=1e-14, abs_tol=0)


def execute_close(
    snapshot: Snapshot,
    close: MarketClose,
    instruction: Instruction | None,
    policy: ReplayPolicy,
) -> ExecutionResult:
    """Model full fractional fills at verified executable prices and one-way costs.

    Normal instructions serve one close. Mandatory opening, joint liquidation,
    and a surviving hedge after permanent stock exit have distinct lifecycles.
    """
    if close != snapshot.market or policy != snapshot.policy:
        raise ValueError(
            "Execution must use the close and policy bound to this snapshot"
        )
    if instruction is not None:
        if tuple(instruction.limits) != tuple(policy.limits):
            raise ValueError("Instruction limits differ from the execution policy")
        if (
            instruction.series_id,
            instruction.hedge_id,
            instruction.strategy_id,
            instruction.source_id,
            instruction.clock_id,
        ) != (
            snapshot.series_id,
            snapshot.hedge_id,
            snapshot.strategy_id,
            snapshot.observation_source_id,
            snapshot.calendar.clock_id,
        ):
            raise ValueError(
                "Instruction belongs to another account, observation source or clock"
            )
        policy.validate_target(instruction.target_ratio)
        clock = snapshot.calendar
        if (
            instruction.execution_session != close.session
            or clock.shift(instruction.signal_session, 1) != close.session
            or clock.shift(instruction.signal_session, 2) != instruction.target_session
        ):
            raise ValueError(
                "Instruction does not match its signal, execution and target clock"
            )

    stock, hedge = snapshot.stock_shares, snapshot.hedge_shares
    status = "hold"
    if snapshot.exited:
        if not hedge:
            status = "exited"
        elif policy.exit_hedge == "after_settlement" and not snapshot.settled:
            status = "awaiting_settlement"
        elif not close.hedge.executable:
            status = "hedge_close_unavailable"
        else:
            status, hedge = "exit_hedge_liquidation", 0.0
    elif not (close.stock.executable and close.hedge.executable):
        status = "pair_untradable"
    elif snapshot.liquidation_due:
        status = "liquidation" if stock or hedge else "closed"
        stock, hedge = 0.0, 0.0
    else:
        # Quote.executable establishes these invariants at runtime.
        assert close.stock.execution_price is not None
        assert close.hedge.execution_price is not None
        stock = policy.notional / close.stock.execution_price
        actual = hedge * close.hedge.execution_price / policy.notional
        # Fractional-share sizing and conversion back to a ratio can round an
        # unchanged boundary position a few machine epsilons outside its limit.
        breached = not isclose(actual, policy.clipped(actual), rel_tol=4 * ulp(1.0))
        if not snapshot.initialized:
            status = "initialization"
            hedge = (
                policy.notional
                * policy.clipped(policy.initial_ratio)
                / close.hedge.execution_price
            )
        elif instruction is None or instruction.status != "available":
            if breached:
                raise ValueError(
                    "A tradable hard-limit breach requires a prescribed available target or fallback"
                )
            status = "no_hedge_instruction"
        else:
            target = instruction.target_ratio
            assert target is not None  # An available Instruction requires a target.
            if breached or not within_band(actual, target, instruction.band):
                status = "hard_limit" if breached else "rebalance"
                hedge = policy.notional * target / close.hedge.execution_price
            else:
                status = "inside_band"

    orders, fills = [], []
    for leg, quantity, quote, cost_bps in (
        ("stock", stock - snapshot.stock_shares, close.stock, policy.stock_cost_bps),
        ("hedge", hedge - snapshot.hedge_shares, close.hedge, policy.hedge_cost_bps),
    ):
        if quantity:
            orders.append(Order(leg, quantity))
            price = quote.execution_price
            assert price is not None  # Only executable legs can produce an order.
            fills.append(
                Fill(leg, quantity, price, abs(quantity) * price * cost_bps / 10_000)
            )
    return ExecutionResult(snapshot, status, tuple(orders), tuple(fills))
