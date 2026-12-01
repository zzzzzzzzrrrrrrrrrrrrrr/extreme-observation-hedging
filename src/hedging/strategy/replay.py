"""Coordinate dated decisions, economic events and independent per-strategy accounts."""

from collections.abc import Iterable
from dataclasses import replace
from math import isfinite

import pandas as pd

from hedging.domain import TradingCalendar
from .accounting import Instruction, MarketClose, ReplayPolicy
from .execution import execute_close, within_band
from .ledger import Ledger

__all__ = ["replay_shares", "replay_returns"]


def _range(calendar, first, last, liquidation):
    first = 0 if first is None else calendar.position(first)
    last = len(calendar.sessions) - 1 if last is None else calendar.position(last)
    if last < first:
        raise ValueError("Inverted replay window")
    sessions = calendar.sessions[first : last + 1]
    if liquidation is not None and calendar.label(liquidation) not in sessions:
        raise ValueError("Schedule liquidation within the declared replay window")
    return sessions


def _label_or_none(calendar, value):
    return None if pd.isna(value) else calendar.label(value)


def _instructions(calendar, sessions, frame, ids, expected_signals, method_id, policy):
    series_id, hedge_id, strategy_id, source_id = ids
    required = {
        "source_id",
        "clock_id",
        "series_id",
        "method_id",
        "strategy_id",
        "hedge_id",
        "signal_session",
        "execution_session",
        "target_session",
        "target_ratio",
        "band",
        "status",
    }
    if not frame.columns.is_unique or not required.issubset(frame):
        raise ValueError("Incomplete instruction schema")
    limit_columns = {"limit_low", "limit_high"}
    provided = limit_columns.intersection(frame.columns)
    if provided:
        if provided != limit_columns:
            raise ValueError("Instruction limits require both bound columns")
        for column, limit in zip(
            ("limit_low", "limit_high"), policy.limits, strict=True
        ):
            if (
                pd.api.types.is_bool_dtype(frame[column])
                or not frame[column].eq(limit).fillna(False).all()
            ):
                raise ValueError("Instruction limits differ from the replay policy")
    for col, expected_id in (
        ("series_id", series_id),
        ("hedge_id", hedge_id),
        ("strategy_id", strategy_id),
        ("source_id", source_id),
        ("clock_id", calendar.clock_id),
    ):
        if not frame[col].eq(expected_id).fillna(False).all():
            raise ValueError(f"Incompatible instruction {col}")
    if method_id is None and not frame.empty:
        method_id = frame["method_id"].iloc[0]
    if (
        not isinstance(method_id, str)
        or not method_id.strip()
        or not frame.method_id.eq(method_id).fillna(False).all()
    ):
        raise ValueError("One named forecast method must supply the account")
    if frame.band.nunique(dropna=False) > 1:
        raise ValueError("Replay each prescribed band in its own account")
    signal_labels = [calendar.label(s) for s in frame.signal_session]
    if len(set(signal_labels)) != len(signal_labels):
        raise ValueError("Duplicate signal identity on the declared clock")
    if "horizon" in frame and not frame.horizon.eq(2).fillna(False).all():
        raise ValueError("A next-close instruction requires the two-session forecast")
    starts = calendar.sessions
    days = set(sessions)
    opportunity = {calendar.shift(s, -1) for s in days}
    opportunity.discard(None)
    if expected_signals is None:
        planned = opportunity.intersection(starts)
    else:
        labels = [calendar.label(s) for s in expected_signals]
        if len(set(labels)) != len(labels) or not set(labels).issubset(starts):
            raise ValueError("Expected distinct signal sessions on this clock")
        planned = opportunity.intersection(labels)
    delivered, by_execution = set(), {}
    for signal, row in zip(signal_labels, frame.itertuples(index=False), strict=True):
        day = _label_or_none(calendar, row.execution_session)
        target = _label_or_none(calendar, row.target_session)
        if day != calendar.shift(signal, 1) or target != calendar.shift(signal, 2):
            raise ValueError(
                "Instruction does not join the declared execution and target clock"
            )
        ratio = None if pd.isna(row.target_ratio) else row.target_ratio
        instruction = Instruction(
            signal,
            day,
            target,
            ratio,
            row.band,
            row.status,
            series_id=series_id,
            hedge_id=hedge_id,
            strategy_id=strategy_id,
            source_id=source_id,
            clock_id=calendar.clock_id,
        )
        policy.validate_target(instruction.target_ratio)
        if day in days:
            delivered.add(signal)
            by_execution[day] = (
                instruction,
                getattr(row, "target_method_id", method_id),
                getattr(row, "primary_status", row.status),
            )
    if planned != delivered:
        raise ValueError("Missing or unexpected planned instruction records")
    return by_execution, method_id


def _instruction_fields(delivery, method_id, source, clock, band):
    instruction, target_method, primary_status = delivery or (None, None, None)
    return dict(
        source_id=source,
        clock_id=clock,
        method_id=method_id,
        target_method_id=target_method,
        primary_status=primary_status,
        band=band,
        instruction_status=instruction.status if instruction else "no_scheduled_signal",
        signal_session=instruction.signal_session if instruction else None,
        execution_session=instruction.execution_session if instruction else None,
        target_session=instruction.target_session if instruction else None,
        target_ratio=instruction.target_ratio if instruction else None,
    )


def _records(calendar, rows, policy):
    frame = pd.DataFrame(rows)
    dtype = calendar.sessions.dtype
    if pd.api.types.is_integer_dtype(dtype):
        dtype = "Int64"
    for name in ("signal_session", "execution_session", "target_session"):
        frame[name] = pd.array([row[name] for row in rows], dtype=dtype)
    return frame.assign(
        initial_cash=policy.initial_cash,
        initial_ratio=policy.initial_ratio,
        limit_low=policy.limits[0],
        limit_high=policy.limits[1],
        stock_cost_bps=policy.stock_cost_bps,
        hedge_cost_bps=policy.hedge_cost_bps,
        exit_hedge=policy.exit_hedge,
        claim_rf=policy.claim_rf or "unspecified",
    )


def replay_shares(
    calendar: TradingCalendar,
    market: Iterable[MarketClose],
    instructions: pd.DataFrame,
    *,
    series_id,
    hedge_id,
    strategy_id: str,
    policy: ReplayPolicy,
    first_session=None,
    last_session=None,
    liquidation_session=None,
    expected_signals=None,
    observation_source_id=None,
    method_id=None,
) -> pd.DataFrame:
    """Replay one stock/method/band from a funded cash account over a complete market clock.

    Provide one MarketClose per requested session, including suspensions. The
    default signal plan covers each possible preceding in-calendar close. Pass
    a prespecified subset for shorter signal lives. Unavailable predictions must
    still have rows. A later payment may require extending the market calendar
    beyond the last eligible signal. Observations and executable prices can come
    from distinct explicitly identified sources.
    """
    sessions = _range(calendar, first_session, last_session, liquidation_session)
    prices = {}
    market_sessions = set(calendar.sessions)
    source = None
    for close in market:
        day = calendar.label(close.session)
        if day in prices or day not in market_sessions:
            raise ValueError("Duplicate or off-clock market close")
        if (close.series_id, close.hedge_id) != (series_id, hedge_id):
            raise ValueError("Market instrument mismatch")
        if source is not None and source != close.source_id:
            raise ValueError("Multiple market sources in one replay")
        prices[day] = close
        source = close.source_id
    if not set(sessions).issubset(prices):
        raise ValueError("An expected market close has no explicit facts")
    signal_source = source if observation_source_id is None else observation_source_id
    by_execution, method_id = _instructions(
        calendar,
        sessions,
        instructions,
        (series_id, hedge_id, strategy_id, signal_source),
        expected_signals,
        method_id,
        policy,
    )
    band = None if instructions.empty else instructions.band.iloc[0]
    last_order = _label_or_none(calendar, liquidation_session)
    book = Ledger(
        policy,
        series_id=series_id,
        hedge_id=hedge_id,
        strategy_id=strategy_id,
        calendar=calendar,
        observation_source_id=signal_source,
    )
    rows = []
    for session in sessions:
        close = prices[session]
        if close.session != session:
            # The same normalized session identity must reach the snapshot and the decision.
            close = replace(close, session=session)
        snapshot = book.prepare(close, liquidate=session == last_order)
        delivery = by_execution.get(session)
        instruction = delivery[0] if delivery else None
        result = execute_close(snapshot, close, instruction, policy)
        record = book.book(result)
        record.update(
            _instruction_fields(
                delivery, method_id, signal_source, calendar.clock_id, band
            )
        )
        rows.append(record)
    return _records(calendar, rows, policy)


def replay_returns(
    calendar: TradingCalendar,
    returns: pd.DataFrame,
    instructions: pd.DataFrame,
    *,
    series_id,
    hedge_id,
    strategy_id: str,
    policy: ReplayPolicy,
    first_session=None,
    last_session=None,
    liquidation_session=None,
    expected_signals=None,
    observation_source_id=None,
    method_id=None,
) -> pd.DataFrame:
    """Idealized fixed-coefficient replay on excess returns with a ratio-turnover proxy.

    Between trading opportunities the last executable coefficient is held
    constant; neither share drift nor transaction costs can be inferred from
    total returns. Input stock_excess and hedge_excess must describe the same
    ending single session. Mark unavailable returns as missing. Settlement is a
    time flag for the explicit hedge-close policy, never an imputed cash value.
    """
    sessions = _range(calendar, first_session, last_session, liquidation_session)
    fields = {
        "session",
        "series_id",
        "hedge_id",
        "source_id",
        "stock_excess",
        "hedge_excess",
        "stock_tradable",
        "hedge_tradable",
        "stock_exit",
        "settlement",
    }
    if not returns.columns.is_unique or not fields.issubset(returns):
        raise ValueError("Incomplete idealized return inputs")
    if (
        returns.source_id.nunique(dropna=False) != 1
        or not returns.series_id.eq(series_id).fillna(False).all()
        or not returns.hedge_id.eq(hedge_id).fillna(False).all()
    ):
        raise ValueError("Return-source or instrument mismatch")
    flags = returns[["stock_tradable", "hedge_tradable", "stock_exit", "settlement"]]
    if flags.isna().any().any() or not all(
        pd.api.types.is_bool_dtype(t) for t in flags.dtypes
    ):
        raise ValueError("Require explicit execution and terminal facts")
    facts = returns.copy()
    facts["session"] = [calendar.label(s) for s in facts.session]
    facts = facts.set_index("session", verify_integrity=True)
    if (
        not facts.index.isin(calendar.sessions).all()
        or not sessions.isin(facts.index).all()
    ):
        raise ValueError("Missing or off-clock return session")
    source = returns.source_id.iloc[0]
    signal_source = source if observation_source_id is None else observation_source_id
    by_execution, method_id = _instructions(
        calendar,
        sessions,
        instructions,
        (series_id, hedge_id, strategy_id, signal_source),
        expected_signals,
        method_id,
        policy,
    )
    band = None if instructions.empty else instructions.band.iloc[0]
    stock = hedge = 0.0
    initialized = exited = settled = closing = False
    last_order = _label_or_none(calendar, liquidation_session)
    rows = []
    for session in sessions:
        row = facts.loc[session]
        old_stock, old_hedge = stock, hedge
        y = row.stock_excess if stock else 0.0
        x = row.hedge_excess if hedge else 0.0
        g = unhedged = float("nan")
        if not stock and not hedge:
            status = "no_opening_exposure"
        elif pd.isna(x) or pd.isna(y) or not isfinite(x) or not isfinite(y):
            status = "missing_return"
        else:
            status = "available"
            unhedged = stock * y
            g = unhedged - hedge * x
        if (row.stock_exit and exited) or (
            row.settlement and (settled or not (exited or row.stock_exit))
        ):
            raise ValueError("Out-of-sequence stock exit or settlement")
        exited |= bool(row.stock_exit)
        settled |= bool(row.settlement)
        closing |= session == last_order
        delivery = by_execution.get(session)
        ins = delivery[0] if delivery else None
        if exited:
            stock = 0.0
            if row.hedge_tradable and (
                policy.exit_hedge == "first_tradable_close" or settled
            ):
                hedge = 0.0
        elif row.stock_tradable and row.hedge_tradable:
            if closing:
                stock = hedge = 0.0
            elif not initialized:
                stock, hedge = 1.0, policy.clipped(policy.initial_ratio)
                initialized = True
            elif ins and ins.status == "available":
                target = ins.target_ratio
                assert target is not None
                if not within_band(hedge, target, ins.band):
                    hedge = target
        record: dict[str, object] = dict(
            series_id=series_id,
            session=session,
            strategy_id=strategy_id,
            hedge_id=hedge_id,
            capability="idealized_returns",
            market_source_id=source,
            notional=policy.notional,
            status=status,
            risk_status=status,
            gross_excess_return=g,
            unhedged_excess_return=unhedged,
            beginning_stock_exposure=old_stock,
            beginning_hedge_exposure=old_hedge,
            ending_stock_exposure=stock,
            ending_hedge_exposure=hedge,
            hedge_turnover_proxy=abs(hedge - old_hedge) * policy.notional,
        )
        record.update(
            _instruction_fields(
                delivery, method_id, signal_source, calendar.clock_id, band
            )
        )
        rows.append(record)
    return _records(calendar, rows, policy)
