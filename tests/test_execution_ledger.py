"""Dollar and share oracles for dated orders, entitlements and actual cash accounting."""

from dataclasses import replace
from math import isnan

import pandas as pd
import pytest

from hedging.domain import TradingCalendar
from hedging.strategy.accounting import (
    Distribution,
    ExecutionResult,
    ExitEvent,
    Fill,
    Instruction,
    MarketClose,
    Order,
    Payment,
    Quote,
    ReplayPolicy,
    Settlement,
)
from hedging.strategy.execution import execute_close
from hedging.strategy.ledger import Ledger
from hedging.strategy.replay import replay_returns, replay_shares


def price(x, *, tradable=True, split=1):
    return Quote(x, x, tradable, split=split)


def close(day, stock, hedge, **changes):
    facts = dict(
        series_id="S",
        hedge_id="SPY",
        source_id="source",
        risk_free=0.0,
        cash_lend_rate=0.0,
        cash_debit_rate=0.0,
        short_fee_rate=0.0,
    )
    return MarketClose(day, stock, hedge, **(facts | changes))


def policy(**changes):
    spec = dict(
        notional=100.0,
        initial_cash=100.0,
        limits=(-2, 2),
        stock_cost_bps=0.0,
        hedge_cost_bps=0.0,
        exit_hedge="first_tradable_close",
        initial_ratio=0.5,
    )
    return ReplayPolicy(**(spec | changes))


def signals(clock, targets, band, *, strategy="M", limits=(-2, 2)):
    dtype = clock.sessions.dtype
    if pd.api.types.is_integer_dtype(dtype):
        dtype = "Int64"
    return pd.DataFrame(
        [
            dict(
                source_id="source",
                clock_id=clock.clock_id,
                series_id="S",
                hedge_id="SPY",
                method_id="fit",
                strategy_id=strategy,
                signal_session=s,
                execution_session=clock.shift(s, 1),
                target_session=clock.shift(s, 2),
                target_ratio=h,
                band=band,
                limit_low=limits[0],
                limit_high=limits[1],
                status="available" if h is not None else "missing_features",
            )
            for s, h in targets
        ]
    ).astype({"execution_session": dtype, "target_session": dtype})


def replay(clock, market, instructions, spec, **kw):
    return replay_shares(
        clock,
        market,
        instructions,
        series_id="S",
        hedge_id="SPY",
        strategy_id="M",
        policy=spec,
        **kw,
    ).set_index("session")


def test_splits_dividends_financing_entry_and_exit_reconcile_in_dollars():
    # At close 13, 20 post-split shares worth 110 earn $5. The 2.5 shares
    # short lose $5 on price and owe $1 in cash. Beginning net exposure is $50.
    clock = TradingCalendar([10, 13, 14, 18, 20])
    market = [
        close(10, price(10), price(20), cash_lend_rate=0.25),
        close(
            13,
            price(5.5, split=2),
            price(22),
            distributions=(
                Distribution("sd", "stock", 0.25),
                Distribution("hd", "hedge", 0.4),
            ),
            cash_lend_rate=0.01,
            short_fee_rate=0.02,
            risk_free=0.01,
        ),
        close(
            14,
            price(5.5, tradable=False),
            price(22),
            payments=(Payment("sd"), Payment("hd")),
        ),
        close(18, price(5.5), price(22)),
        close(20, price(5.5), price(22)),
    ]
    decisions = signals(clock, [(10, 0.5), (13, -1), (14, 0.5), (18, None)], 0.1)
    ledger = replay(
        clock,
        market,
        decisions,
        policy(stock_cost_bps=100, hedge_cost_bps=200),
        liquidation_session=20,
    )
    assert ledger.loc[10, "risk_status"] == "no_opening_exposure"
    assert ledger.loc[
        10, ["stock_shares", "hedge_shares", "cash", "equity", "net_pnl"]
    ].tolist() == pytest.approx([10, 2.5, 48, 98, -2])
    assert len(ledger.loc[10, "orders"]) == len(ledger.loc[10, "fills"]) == 2
    split = ledger.loc[13]
    assert split.execution_status == "inside_band" and split.pretrade_stock_shares == 20
    assert [
        split.stock_holding_pnl,
        split.hedge_holding_pnl,
        split.dividend_accrual,
        split.distributions_receivable,
    ] == pytest.approx([15, -6, 4, 4])
    assert [split.gross_excess_return, split.unhedged_excess_return] == pytest.approx(
        [0.085, 0.14]
    )
    assert [
        split.stock_turnover,
        split.hedge_turnover,
        split.transaction_cost,
        split.cash_interest,
        split.short_borrow_cost,
    ] == pytest.approx([10, 0, 0.1, 0.48, 1])
    assert [split.gross_pnl, split.net_pnl, split.cash, split.equity] == pytest.approx(
        [9, 8.38, 57.38, 106.38]
    )
    suspended = ledger.loc[14]
    assert suspended.execution_status == "pair_untradable" and not suspended.fills
    assert [
        suspended.stock_distributions_paid,
        suspended.hedge_distributions_paid,
        suspended.cash,
        suspended.net_pnl,
    ] == pytest.approx([5, -1, 61.38, 0])
    assert ledger.loc[18, "signal_session"] == 14
    assert ledger.loc[18, "hedge_shares"] == 2.5
    assert ledger.loc[
        20,
        [
            "stock_shares",
            "hedge_shares",
            "stock_turnover",
            "hedge_turnover",
            "transaction_cost",
            "cash",
        ],
    ].tolist() == pytest.approx([0, 0, 100, 55, 2.1, 104.28])
    assert ledger.net_pnl.sum() == pytest.approx(ledger.equity.iloc[-1] - 100)


def test_equal_spy_total_returns_have_different_orders_and_equal_holding_pnl():
    clock = TradingCalendar([0, 1, 2])
    ins = signals(clock, [(0, 1.0)], 0.01)
    first = close(0, price(10), price(100))
    up = close(1, price(10), price(102))
    div = close(
        1,
        price(10),
        price(100),
        distributions=(Distribution("spyD", "hedge", 2),),
        payments=(Payment("spyD"),),
    )
    # One share short. A $2 price rise increases dollar exposure to 102.
    # A $2 distribution creates a $2 cash obligation and leaves exposure at 100.
    args = dict(first_session=0, last_session=1)
    a = replay(clock, [first, up], ins, policy(initial_ratio=1.0), **args).loc[1]
    b = replay(clock, [first, div], ins, policy(initial_ratio=1.0), **args).loc[1]
    assert [
        a.gross_pnl,
        b.gross_pnl,
        a.gross_excess_return,
        b.gross_excess_return,
    ] == pytest.approx([-2, -2, -0.02, -0.02])
    assert [
        a.hedge_turnover,
        b.hedge_turnover,
        a.hedge_shares,
        b.hedge_shares,
    ] == pytest.approx([2, 0, 100 / 102, 1])
    assert b.hedge_distributions_paid == -2


def test_unavailable_marks_stale_signals_and_audited_instruction_coverage():
    clock = TradingCalendar([10, 11, 15, 21, 30])
    market = [
        close(10, price(10), price(10)),
        close(11, Quote(None, None, False), price(10)),
        close(15, price(10), price(10)),
        close(21, price(10), price(10)),
        close(30, price(10), price(10)),
    ]
    ins = signals(clock, [(10, 1.0), (11, 0.0), (15, 0.25), (21, None)], 0)
    ledger = replay(clock, market, ins, policy(initial_ratio=0.5))
    assert ledger.loc[11, "risk_status"] == "missing_mark"
    assert ledger.loc[11, "valuation_status"] == "unknown" and isnan(
        ledger.loc[11, "net_pnl"]
    )
    assert (
        ledger.loc[15, "risk_status"] == "missing_mark"
        and ledger.loc[15, "valuation_status"] == "available"
    )
    assert ledger.loc[15, "hedge_shares"] == 0
    assert (
        ledger.loc[21, "risk_status"] == "available"
        and ledger.loc[21, "hedge_shares"] == 2.5
    )
    with pytest.raises(ValueError, match="planned instruction"):
        replay(clock, market, ins.iloc[1:], policy())
    with pytest.raises(ValueError, match="execution and target clock"):
        replay(clock, market, ins.assign(execution_session=[15, 15, 21, 30]), policy())
    with pytest.raises(ValueError, match="explicit facts"):
        replay(clock, market[1:], ins, policy())


@pytest.mark.parametrize(
    "rule,exit_position", [("first_tradable_close", 0), ("after_settlement", 2)]
)
def test_unknown_terminal_claim_and_verified_later_cash_settlement(rule, exit_position):
    clock = TradingCalendar([0, 1, 2, 3, 4])
    gone = Quote(None, None, False)
    market = [
        close(0, price(10), price(20)),
        close(1, gone, price(20), exit_event=ExitEvent(None)),
        close(2, gone, price(20)),
        close(3, gone, price(20), settlement=Settlement(4)),
        close(4, gone, price(20)),
    ]
    ins = signals(clock, [(0, None)], 0.1)
    out = replay(
        clock,
        market,
        ins,
        policy(initial_ratio=0.4, exit_hedge=rule),
        expected_signals=[0],
    )
    assert (
        out.loc[1, "hedge_shares"] == exit_position and out.loc[1, "stock_shares"] == 0
    )
    assert out.loc[1:2, "valuation_status"].eq("unknown").all()
    assert out.loc[1:2, "terminal_receivable"].isna().all()
    assert out.loc[1:3, "risk_status"].eq("unknown_settlement").all()
    assert out.loc[1:3, "net_pnl"].isna().all()
    assert out.loc[
        3, ["stock_shares", "hedge_shares", "settlement_cash", "equity"]
    ].tolist() == [0, 0, 40, 40]
    assert out.loc[4, "risk_status"] == "no_opening_exposure"


def test_verified_zero_settlement_is_total_loss_and_hedge_close_waits_for_a_quote():
    clock = TradingCalendar([0, 1, 2, 3])
    gone = Quote(None, None, False)
    market = [
        close(0, price(10), price(20)),
        close(
            1,
            gone,
            price(20, tradable=False),
            exit_event=ExitEvent(0.0),
            settlement=Settlement(0.0),
        ),
        close(2, gone, price(25)),
        close(3, gone, price(25)),
    ]
    out = replay(
        clock,
        market,
        signals(clock, [(0, None)], 0),
        policy(initial_ratio=0.4),
        expected_signals=[0],
    )
    assert (
        out.loc[1, "gross_excess_return"] == -1
        and out.loc[1, "execution_status"] == "hedge_close_unavailable"
    )
    assert out.loc[2, "gross_pnl"] == -10 and out.loc[2, "hedge_shares"] == 0
    assert out.loc[2, "beginning_stock_exposure"] == 0
    assert out.loc[3, "equity"] == -10


def test_hard_limit_overrides_a_wide_band_and_needs_a_valid_target():
    clock = TradingCalendar([0, 1, 2])
    market = [close(0, price(10), price(10)), close(1, price(10), price(12))]
    ins = signals(clock, [(0, 0.9)], 2, limits=(-1, 1))
    spec = policy(initial_ratio=1.0, limits=(-1, 1))
    out = replay(clock, market, ins, spec, last_session=1)
    assert out.loc[1, "execution_status"] == "hard_limit"
    assert [out.loc[1, "hedge_turnover"], out.loc[1, "hedge_shares"]] == pytest.approx(
        [30, 7.5]
    )
    with pytest.raises(ValueError, match="prescribed available target"):
        replay(
            clock,
            market,
            signals(clock, [(0, None)], 2, limits=(-1, 1)),
            spec,
            last_session=1,
        )


def test_partial_fills_unique_snapshot_and_independent_execution_valuation_prices():
    ledger = Ledger(
        policy(initial_ratio=0),
        series_id="S",
        hedge_id="SPY",
        strategy_id="M",
        calendar=TradingCalendar([0, 1]),
    )
    market = close(0, Quote(10, 9, True), price(20))
    snap = ledger.prepare(market)
    result = execute_close(snap, market, None, policy(initial_ratio=0))
    assert result.orders == (Order("stock", 10),) and snap.stock_shares == 0
    with pytest.raises(ValueError, match="exceed"):
        ledger.book(replace(result, fills=(Fill("stock", 11, 10, 0),)))
    partial = replace(result, fills=(Fill("stock", 6, 10, 0.5),))
    row = ledger.book(partial)
    assert [
        row["stock_shares"],
        row["cash"],
        row["gross_pnl"],
        row["net_pnl"],
        row["equity"],
    ] == [6, 39.5, -6, -6.5, 93.5]
    assert not row["initialized"]
    with pytest.raises(ValueError, match="fresh execution"):
        ledger.book(partial)
    next_market = close(1, price(9, tradable=False), price(20))
    si = ledger.prepare(next_market)
    fake = ExecutionResult(si, "fake", (Order("stock", 1),), (Fill("stock", 1, 9, 0),))
    with pytest.raises(ValueError, match="executable leg"):
        ledger.book(fake)
    row = ledger.book(execute_close(si, next_market, None, policy(initial_ratio=0)))
    assert row["stock_shares"] == 6 and not row["fills"]


def test_short_cash_balance_pays_debit_rate_and_each_run_has_its_own_book():
    clock = TradingCalendar([0, 1, 2])
    market = [
        close(0, price(10), price(20)),
        close(1, price(10), price(20), cash_debit_rate=0.03, cash_lend_rate=0.01),
    ]
    ins = signals(clock, [(0, 0)], 0.1)
    spec = policy(initial_ratio=-0.5, initial_cash=0)
    a = replay(clock, market, ins, spec, last_session=1)
    b = replay_shares(
        clock,
        market,
        ins.assign(strategy_id="other"),
        series_id="S",
        hedge_id="SPY",
        strategy_id="other",
        policy=policy(initial_ratio=0.0),
        last_session=1,
    ).set_index("session")
    assert a.loc[0, "cash"] == -150 and a.loc[1, "cash_interest"] == -4.5
    assert a.loc[0, "hedge_shares"] == -2.5 and b.loc[0, "hedge_shares"] == 0
    assert b.loc[1, "cash_interest"] == 0


def test_public_execution_binds_clock_instrument_strategy_observation_and_market_facts():
    clock = TradingCalendar([100, 103, 108, 111])
    spec = policy(initial_ratio=0.0)
    ledger = Ledger(
        spec, series_id="S", hedge_id="SPY", strategy_id="M", calendar=clock
    )
    m0 = close(100, price(100), price(20))
    snapshot = ledger.prepare(m0)
    with pytest.raises(ValueError, match="bound to this snapshot"):
        execute_close(
            snapshot, replace(m0, source_id="wrong-close", stock=price(50)), None, spec
        )
    with pytest.raises(ValueError, match="bound to this snapshot"):
        execute_close(snapshot, replace(m0, stock=price(50)), None, spec)
    expected = execute_close(snapshot, m0, None, spec)
    with pytest.raises(ValueError, match="bound executable quote"):
        ledger.book(replace(expected, fills=(Fill("stock", 1, 50.0, 0.0),)))
    ledger.book(expected)
    market = close(103, price(100), price(20))
    current = ledger.prepare(market)
    valid = Instruction(
        100,
        103,
        108,
        0.5,
        0.0,
        "available",
        series_id="S",
        hedge_id="SPY",
        strategy_id="M",
        source_id="source",
        clock_id=clock.clock_id,
        limits=spec.limits,
    )
    for changes in (
        dict(series_id="other"),
        dict(hedge_id="another SPY"),
        dict(strategy_id="other"),
        dict(clock_id="other"),
        dict(source_id="other"),
    ):
        with pytest.raises(ValueError, match="another account"):
            execute_close(current, market, replace(valid, **changes), spec)
    for changes in (
        dict(signal_session=108),
        dict(target_session=100),
        dict(execution_session=111),
    ):
        with pytest.raises(ValueError, match="target clock"):
            execute_close(current, market, replace(valid, **changes), spec)
    booked = ledger.book(execute_close(current, market, valid, spec))
    assert booked["hedge_shares"] == 2.5 and booked["gross_pnl"] == 0


def test_residual_settlement_entitlement_is_risk_after_shares_are_extinguished():
    clock = TradingCalendar([1, 3, 5, 7])
    gone = Quote(None, None, False)
    market = [
        close(1, price(100), price(50)),
        close(3, gone, price(50), exit_event=ExitEvent(80)),
        close(5, gone, price(50), settlement=Settlement(60)),
        close(7, gone, price(50)),
    ]
    decision = signals(clock, [(1, None)], 0.0)

    def run(rf_setting, facts):
        return replay(
            clock,
            facts,
            decision,
            policy(initial_ratio=0.0, claim_rf=rf_setting),
            expected_signals=[1],
        )

    test = run(None, market)
    assert test.loc[3:5, "gross_excess_return"].tolist() == pytest.approx([-0.2, -0.2])
    assert (
        test.loc[5, "unhedged_excess_return"] == -0.2
        and test.loc[5, "gross_pnl"] == -20
    )
    assert test.loc[7, "risk_status"] == "no_opening_exposure"
    with_interest = market.copy()
    with_interest[2] = replace(market[2], risk_free=0.01)
    assert run(None, with_interest).loc[5, "risk_status"] == "claim_rf_unspecified"
    assert run("shares_only", with_interest).loc[
        5, "gross_excess_return"
    ] == pytest.approx(-0.2)
    assert run("shares_and_claims", with_interest).loc[
        5, "gross_excess_return"
    ] == pytest.approx(-0.208)


def test_post_liquidation_distribution_payment_uses_locked_entitlement_shares():
    clock = TradingCalendar([0, 1, 2, 3])
    market = [
        close(0, price(50), price(10)),
        close(1, price(47), price(10), distributions=(Distribution("d", "stock", 3),)),
        close(
            2,
            price(47),
            price(10),
            payments=(Payment("d", 2),),
            cash_lend_rate=0.1,
        ),
        close(3, price(47), price(10)),
    ]
    out = replay(
        clock,
        market,
        signals(clock, [(0, None)], 0),
        policy(initial_ratio=0.0),
        expected_signals=[0],
        liquidation_session=1,
    )
    assert out.loc[1, "gross_pnl"] == 0 and not out.loc[1, "stock_shares"]
    assert out.loc[1, ["cash", "distributions_receivable", "equity"]].tolist() == [
        94,
        6,
        100,
    ]
    assert out.loc[
        2, ["beginning_stock_claim", "stock_distributions_paid", "gross_pnl"]
    ].tolist() == [6, 4, -2]
    # The $4 payment settles a $6 claim; only the opening $94 cash earns interest.
    assert out.loc[
        2, ["cash_interest", "net_pnl", "cash", "equity"]
    ].tolist() == pytest.approx([9.4, 7.4, 107.4, 107.4])
    assert (
        out.loc[2, "gross_excess_return"] == -0.02
        and out.loc[2, "risk_status"] == "available"
    )
    assert out.loc[3, "risk_status"] == "no_opening_exposure"


def test_signal_date_aliases_cannot_replace_an_order_for_the_same_execution_close():
    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    clock = TradingCalendar(days)
    market = [close(day, price(10), price(10)) for day in days[:2]]
    instructions = signals(clock, [(days[0], 0.25), (days[0], 1.75)], 0)
    instructions["signal_session"] = pd.Series([days[0], "2024-01-02"], dtype=object)
    for delivery in (instructions, instructions.iloc[::-1]):
        with pytest.raises(ValueError, match="Duplicate"):
            replay(clock, market, delivery, policy(), last_session=days[1])
    # Either representation remains valid as a single instruction.
    for position, shares in enumerate((2.5, 17.5)):
        out = replay(
            clock, market, instructions.iloc[[position]], policy(), last_session=days[1]
        )
        assert out.loc[days[1], "hedge_shares"] == shares


@pytest.mark.parametrize(
    "initial_cash,fee_bps,credit_rate,start_value,end_value,financing,fee",
    [(100, 0, 0, 100, 80, 0, 0), (121, 100, 0.1, 120, 101.2, 2, 0.8)],
)
def test_final_fill_recovers_cash_pnl_when_the_liquidated_leg_has_no_close_mark(
    initial_cash, fee_bps, credit_rate, start_value, end_value, financing, fee
):
    clock = TradingCalendar([3, 7])
    settings = policy(
        initial_ratio=0, initial_cash=initial_cash, stock_cost_bps=fee_bps
    )
    stock_entry = close(3, price(10), price(20))
    stock_exit = close(7, Quote(8, None, True), price(20), cash_lend_rate=credit_rate)
    for shares_sold in (10, 9):
        ledger = Ledger(
            settings, series_id="S", hedge_id="SPY", strategy_id="M", calendar=clock
        )
        snapshot = ledger.prepare(stock_entry)
        first = ledger.book(execute_close(snapshot, stock_entry, None, settings))
        assert first["equity"] == start_value
        snapshot = ledger.prepare(stock_exit, liquidate=True)
        result = execute_close(snapshot, stock_exit, None, settings)
        fill = result.fills[0]
        partial = replace(
            fill, quantity=-shares_sold, cost=fill.cost * shares_sold / 10
        )
        row = ledger.book(replace(result, fills=(partial,)))
        assert row["risk_status"] == "missing_mark"
        assert all(
            isnan(row[field])
            for field in (
                "stock_holding_pnl",
                "execution_mark_pnl",
                "gross_excess_return",
            )
        )
        if shares_sold == 10:
            # Cash receipts establish the full account change. The separate
            # price-drift and execution-to-mark contributions remain unknown.
            assert row["gross_pnl"] == pytest.approx(-20)
            assert row["net_pnl"] == pytest.approx(end_value - start_value)
            assert row["equity"] == pytest.approx(end_value)
            assert row["financing"] == pytest.approx(financing)
            assert row["transaction_cost"] == pytest.approx(fee)
            assert first["net_pnl"] + row["net_pnl"] == pytest.approx(
                end_value - initial_cash
            )
        else:
            assert row["stock_shares"] == 1
            assert all(
                isnan(row[field]) for field in ("equity", "gross_pnl", "net_pnl")
            )


@pytest.mark.parametrize("initial_ratio", [-1.0, 1.0])
def test_unchanged_boundary_position_with_fractional_shares_needs_no_fallback(
    initial_ratio,
):
    clock = TradingCalendar([0, 1, 2])
    spec = policy(initial_ratio=initial_ratio, limits=(-1, 1))
    targets = signals(clock, [(0, None)], 0, limits=spec.limits)
    opening = close(0, price(10), price(95.02))
    market = [opening, close(1, price(10), price(95.02))]
    out = replay(clock, market, targets, spec, last_session=1)
    assert out.loc[1, "execution_status"] == "no_hedge_instruction"
    assert out.loc[1, "hedge_turnover"] == 0
    # This observed price change breaches the bound economically on either side.
    market[1] = close(1, price(10), price(95.0200001))
    with pytest.raises(ValueError, match="hard-limit breach"):
        replay(clock, market, targets, spec, last_session=1)


@pytest.mark.parametrize("mode", ["shares", "returns"])
def test_replay_binds_both_instruction_limits_and_publishes_the_funded_protocol(mode):
    clock = TradingCalendar([1, 2, 3])
    spec = policy(
        initial_ratio=0.1, limits=(-0.5, 1.5), stock_cost_bps=2, hedge_cost_bps=3
    )
    manual = signals(clock, [(1, 0.25)], 0.1, limits=spec.limits)
    if mode == "shares":
        run = replay_shares
        facts = [close(day, price(10), price(10)) for day in [1, 2]]
    else:
        run = replay_returns
        facts = pd.DataFrame(
            dict(
                session=[1, 2],
                series_id="S",
                hedge_id="SPY",
                source_id="source",
                stock_excess=0.01,
                hedge_excess=0.02,
                stock_tradable=True,
                hedge_tradable=True,
                stock_exit=False,
                settlement=False,
            )
        )

    def replay_with(instructions):
        return run(
            clock,
            facts,
            instructions,
            series_id="S",
            hedge_id="SPY",
            strategy_id="M",
            policy=spec,
            last_session=2,
        )

    signed = manual.assign(limit_low=-0.5, limit_high=1.5)
    # The requested .25 would pass every supplied bound. The declaration itself
    # has to match, including on intervals without an economic limit breach.
    for wrong in (
        signed.assign(limit_low=-1.0),
        signed.assign(limit_high=2.0),
        signed.drop(columns="limit_high"),
        signed.drop(columns="limit_low"),
    ):
        with pytest.raises(ValueError, match="limits"):
            replay_with(wrong)
    for outside in (-0.6, 1.6):
        with pytest.raises(ValueError, match="limits"):
            replay_with(manual.assign(target_ratio=outside))
    with pytest.raises(ValueError, match="limits"):
        replay_with(signed.drop(columns=["limit_low", "limit_high"]))
    matched = replay_with(signed)
    stamps = dict(
        notional=100.0,
        initial_cash=100.0,
        initial_ratio=0.1,
        limit_low=-0.5,
        limit_high=1.5,
        stock_cost_bps=2.0,
        hedge_cost_bps=3.0,
        exit_hedge="first_tradable_close",
        claim_rf="unspecified",
    )
    for column, expected in stamps.items():
        assert matched[column].eq(expected).all()
