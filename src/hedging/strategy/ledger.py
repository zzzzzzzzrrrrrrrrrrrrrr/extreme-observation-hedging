"""Share-and-cash accounting with dated entitlements and a single close commit."""

from dataclasses import dataclass, field, replace
from math import isclose, isfinite, nan

from .accounting import ExecutionResult, MarketClose, ReplayPolicy, Snapshot

__all__ = ["Ledger"]


def _value(units, mark):
    if units == 0:
        return 0.0
    return nan if mark is None else units * mark


@dataclass(frozen=True)
class _Claim:
    leg: str
    units: float
    mark: float | None

    @property
    def value(self):
        return _value(self.units, self.mark)


@dataclass
class _Balances:
    cash: float
    stock: float = 0.0
    hedge: float = 0.0
    claims: dict = field(default_factory=dict)
    seen: frozenset = frozenset()
    exit_claim: _Claim | None = None
    exited: bool = False
    settled: bool = False
    initialized: bool = False
    liquidation_due: bool = False

    def claim_value(self, leg):
        total = sum(claim.value for claim in self.claims.values() if claim.leg == leg)
        if leg == "stock" and self.exit_claim is not None:
            total += self.exit_claim.value
        return total

    def marked(self, close):
        stock_value = _value(self.stock, close.stock.valuation_price if close else None)
        short_value = _value(self.hedge, close.hedge.valuation_price if close else None)
        return (
            stock_value,
            short_value,
            stock_value + self.claim_value("stock"),
            -short_value + self.claim_value("hedge"),
        )


def _events(balances, close):
    paid = {"stock": 0.0, "hedge": 0.0}
    accrued = {"stock": 0.0, "hedge": 0.0}
    for event in close.distributions:
        if event.event_id in balances.seen:
            raise ValueError("Repeated distribution identity")
        if event.leg == "stock" and balances.exited:
            raise ValueError("Post-exit payment must refer to a prior entitlement")
        units = balances.stock if event.leg == "stock" else -balances.hedge
        claim = _Claim(event.leg, units, event.per_share)
        balances.claims[event.event_id] = claim
        balances.seen = balances.seen.union((event.event_id,))
        accrued[event.leg] += claim.value

    for payment in close.payments:
        if payment.event_id not in balances.claims:
            raise ValueError("Payment without an outstanding entitlement")
        claim = balances.claims.pop(payment.event_id)
        amount = _value(
            claim.units, claim.mark if payment.per_share is None else payment.per_share
        )
        if not isfinite(amount):
            raise ValueError(
                "An unknown cash entitlement needs a verified payment amount"
            )
        paid[claim.leg] += amount

    if close.exit_event is not None:
        if balances.exited:
            raise ValueError("Repeated permanent stock exit")
        balances.exit_claim = _Claim(
            "stock", balances.stock, close.exit_event.value_per_share
        )
        balances.exited = True
        balances.stock = 0.0
    settlement_cash = 0.0
    if close.settlement is not None:
        if balances.exit_claim is None:
            raise ValueError("Stock settlement without an outstanding exit claim")
        settlement_cash = _value(
            balances.exit_claim.units, close.settlement.value_per_share
        )
        balances.exit_claim = None
        balances.settled = True
    balances.cash += paid["stock"] + paid["hedge"] + settlement_cash
    return paid, accrued, settlement_cash


def _financing(cash, short_value, close):
    if close.cash_lend_rate == close.cash_debit_rate == 0:
        interest = 0.0
    else:
        rate = close.cash_lend_rate if cash >= 0 else close.cash_debit_rate
        interest = cash * rate
    fee = short_value * close.short_fee_rate if close.short_fee_rate else 0.0
    return interest, fee


def _verify_fills(result, close):
    ordered = {order.leg: order.quantity for order in result.orders}
    if len(ordered) != len(result.orders):
        raise ValueError("Multiple orders for the same account leg")
    filled = {}
    for fill in result.fills:
        if fill.leg not in ordered or (fill.quantity > 0) != (ordered[fill.leg] > 0):
            raise ValueError("Unmatched fill or unexpected side")
        quote = getattr(close, fill.leg)
        if not quote.executable:
            raise ValueError("A fill requires an executable leg")
        if fill.price != quote.execution_price:
            raise ValueError(
                "Modeled fill price differs from the bound executable quote"
            )
        filled[fill.leg] = filled.get(fill.leg, 0.0) + abs(fill.quantity)
        limit = abs(ordered[fill.leg])
        if filled[fill.leg] > limit and not isclose(
            filled[fill.leg], limit, rel_tol=1e-14
        ):
            raise ValueError("Fills exceed the requested quantity")


class Ledger:
    """Own one account and commit each close exactly once, after modeled fills.

    prepare() stages splits, accruals, cash payments, terminal claims and financing
    on a copy of the prior balances. book() accepts only fills for that snapshot.
    A failed validation leaves the committed balances and cash unchanged.
    """

    def __init__(
        self,
        policy: ReplayPolicy,
        *,
        series_id,
        hedge_id,
        strategy_id,
        calendar,
        observation_source_id=None,
    ):
        self.calendar = calendar
        self.observation_source_id = observation_source_id
        self.policy = policy
        self.series_id = series_id
        self.hedge_id = hedge_id
        self.strategy_id = strategy_id
        self._balances = _Balances(policy.initial_cash)
        self._previous = None
        self._pending = None

    def prepare(self, close: MarketClose, *, liquidate=False) -> Snapshot:
        if (close.series_id, close.hedge_id) != (self.series_id, self.hedge_id):
            raise ValueError("Market facts for another account")
        position = self.calendar.position(close.session)
        if self._previous is not None and (
            position != self.calendar.position(self._previous.session) + 1
            or close.source_id != self._previous.source_id
        ):
            raise ValueError("Close order or market source mismatch")
        if self._pending is not None:
            raise ValueError("Book the pending close before preparing another")
        before = self._balances
        after = replace(before, claims=before.claims.copy())
        stock_value, short_value, old_stock_leg, old_hedge_leg = before.marked(
            self._previous
        )
        after.stock *= close.stock.split
        after.hedge *= close.hedge.split
        paid, accrued, settlement = _events(after, close)
        # Funding occurs at the first replay close. Accrual begins over the next interval.
        interest = fee = 0.0
        if self._previous is not None:
            interest, fee = _financing(
                before.cash, short_value if before.hedge > 0 else 0.0, close
            )
        after.cash += interest - fee
        after.liquidation_due |= liquidate
        _, _, new_stock_leg, new_hedge_leg = after.marked(close)
        stock_gain = new_stock_leg - old_stock_leg + paid["stock"] + settlement
        hedge_gain = new_hedge_leg - old_hedge_leg + paid["hedge"]
        n = self.policy.notional
        stock_claim, hedge_claim = (
            before.claim_value("stock"),
            before.claim_value("hedge"),
        )
        held_claim = bool(
            (before.exit_claim and before.exit_claim.units)
            or any(claim.units for claim in before.claims.values())
        )
        if any(
            x.exit_claim and not isfinite(x.exit_claim.value) for x in (before, after)
        ):
            risk_status = "unknown_settlement"
        elif not before.stock and not before.hedge and not held_claim:
            risk_status = "no_opening_exposure"
        elif not isfinite(stock_gain + hedge_gain):
            risk_status = "missing_mark"
        elif close.risk_free is None:
            risk_status = "missing_rf"
        elif (
            close.risk_free
            and (stock_claim or hedge_claim)
            and self.policy.claim_rf is None
        ):
            risk_status = "claim_rf_unspecified"
        else:
            risk_status = "available"
        gross_return = unhedged = nan
        if risk_status == "available":
            stock_basis = stock_value
            hedge_basis = -short_value
            if self.policy.claim_rf == "shares_and_claims":
                stock_basis += stock_claim
                hedge_basis += hedge_claim
            unhedged = (stock_gain - stock_basis * close.risk_free) / n
            gross_return = unhedged + (hedge_gain - hedge_basis * close.risk_free) / n
        snapshot = Snapshot(
            close.session,
            self.series_id,
            self.hedge_id,
            self.strategy_id,
            after.stock,
            after.hedge,
            after.cash,
            after.initialized,
            after.exited,
            after.settled,
            after.liquidation_due,
            market=close,
            calendar=self.calendar,
            observation_source_id=self.observation_source_id or close.source_id,
            policy=self.policy,
        )
        record = dict(
            series_id=self.series_id,
            hedge_id=self.hedge_id,
            strategy_id=self.strategy_id,
            session=close.session,
            market_source_id=close.source_id,
            capability="share_and_cash",
            notional=n,
            status=risk_status,
            risk_status=risk_status,
            risk_free=close.risk_free,
            beginning_equity=before.cash + old_stock_leg + old_hedge_leg,
            beginning_stock_claim=stock_claim,
            beginning_hedge_claim=hedge_claim,
            claim_rf=self.policy.claim_rf,
            beginning_stock_shares=before.stock,
            beginning_hedge_shares=before.hedge,
            beginning_stock_exposure=stock_value / n,
            beginning_hedge_exposure=short_value / n,
            stock_split=close.stock.split,
            hedge_split=close.hedge.split,
            pretrade_stock_shares=after.stock,
            pretrade_hedge_shares=after.hedge,
            stock_holding_pnl=stock_gain,
            hedge_holding_pnl=hedge_gain,
            gross_excess_return=gross_return,
            unhedged_excess_return=unhedged,
            dividend_accrual=accrued["stock"] + accrued["hedge"],
            stock_distributions_paid=paid["stock"],
            hedge_distributions_paid=paid["hedge"],
            settlement_cash=settlement,
            cash_interest=interest,
            short_borrow_cost=fee,
            financing=interest - fee,
            exited=after.exited,
            settled=after.settled,
            stock_execution_price=close.stock.execution_price,
            hedge_execution_price=close.hedge.execution_price,
            stock_valuation_price=close.stock.valuation_price,
            hedge_valuation_price=close.hedge.valuation_price,
        )
        self._pending = (snapshot, close, after, record)
        return snapshot

    def book(self, result: ExecutionResult) -> dict:
        if self._pending is None or result.snapshot is not self._pending[0]:
            raise ValueError(
                "A fresh execution result for this account and close is required"
            )
        _, close, staged, record = self._pending
        _verify_fills(result, close)
        after = replace(staged)
        record = record.copy()
        trade_mark = cost = 0.0
        turnover = {"stock": 0.0, "hedge": 0.0}
        for fill in result.fills:
            dollars = fill.quantity * fill.price
            turnover[fill.leg] += abs(dollars)
            cost += fill.cost
            if fill.leg == "stock":
                after.stock += fill.quantity
                after.cash -= dollars
                trade_mark += (
                    _value(fill.quantity, close.stock.valuation_price) - dollars
                )
            else:
                after.hedge += fill.quantity
                after.cash += dollars
                trade_mark += dollars - _value(
                    fill.quantity, close.hedge.valuation_price
                )
        after.cash -= cost
        if after.stock < 0:
            raise ValueError(
                "The long-stock account cannot sell more stock than it owns"
            )
        if result.status == "initialization":
            after.initialized = isclose(
                after.stock * close.stock.execution_price, self.policy.notional
            ) and isclose(
                after.hedge * close.hedge.execution_price,
                self.policy.clipped(self.policy.initial_ratio) * self.policy.notional,
                abs_tol=1e-14,
            )
        _, _, stock_leg, hedge_leg = after.marked(close)
        equity = after.cash + stock_leg + hedge_leg
        gross_pnl = (
            record["stock_holding_pnl"] + record["hedge_holding_pnl"] + trade_mark
        )
        net_pnl = gross_pnl + record["financing"] - cost
        opening_equity = record["beginning_equity"]
        if not isfinite(net_pnl) and isfinite(opening_equity) and isfinite(equity):
            # Liquidation can establish closing wealth without a separate market
            # mark. Its cash balance already includes the actual fees and financing.
            net_pnl = equity - opening_equity
            if not isfinite(gross_pnl) and isfinite(record["financing"]):
                gross_pnl = net_pnl - record["financing"] + cost
        record.update(
            execution_status=result.status,
            orders=result.orders,
            fills=result.fills,
            stock_shares=after.stock,
            hedge_shares=after.hedge,
            cash=after.cash,
            stock_turnover=turnover["stock"],
            hedge_turnover=turnover["hedge"],
            turnover=sum(turnover.values()),
            transaction_cost=cost,
            transaction_cost_bps=10_000 * cost / self.policy.notional,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            execution_mark_pnl=trade_mark,
            distributions_receivable=sum(
                claim.value for claim in after.claims.values()
            ),
            terminal_receivable=after.exit_claim.value if after.exit_claim else 0.0,
            valuation_status="available" if isfinite(equity) else "unknown",
            equity=equity,
            initialized=after.initialized,
        )
        self._balances = after
        self._previous = close
        self._pending = None
        return record
