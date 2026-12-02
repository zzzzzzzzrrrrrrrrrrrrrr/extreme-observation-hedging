"""Immutable inputs and receipts for one stock–hedge share account.

Both legs use raw, post-action prices in the account currency. Hedge quantities
are short-positive throughout. Rates are decimals for the ending interval.
"""

from dataclasses import KW_ONLY, dataclass
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hedging.domain import TradingCalendar

__all__ = [
    "Quote",
    "Distribution",
    "Payment",
    "ExitEvent",
    "Settlement",
    "MarketClose",
    "ReplayPolicy",
    "Snapshot",
    "Instruction",
    "Order",
    "Fill",
    "ExecutionResult",
]


def _finite(value, description, *, minimum=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or (minimum is not None and value < minimum)
    ):
        raise ValueError(f"Invalid {description}")


@dataclass(frozen=True)
class Quote:
    """Independent executable and valuation prices, plus the ex-date share multiplier."""

    execution_price: float | None
    valuation_price: float | None
    tradable: bool
    _: KW_ONLY
    split: float = 1.0

    def __post_init__(self):
        for price in (self.execution_price, self.valuation_price):
            if price is not None:
                _finite(price, "raw price", minimum=0)
        if self.execution_price == 0:
            raise ValueError("A zero price cannot size an order")
        if not isinstance(self.tradable, bool):
            raise ValueError("Declare tradability for each leg")
        _finite(self.split, "share multiplier")
        if self.split <= 0:
            raise ValueError("A share multiplier must be positive")

    @property
    def executable(self):
        return self.tradable and self.execution_price is not None


@dataclass(frozen=True)
class Distribution:
    """One ex-date entitlement per post-split share. None declares an unknown amount."""

    event_id: str
    leg: str
    per_share: float | None

    def __post_init__(self):
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("A distribution needs an event identity")
        if self.leg not in ("stock", "hedge"):
            raise ValueError("Specify the leg entitled to the distribution")
        if self.per_share is not None:
            _finite(self.per_share, "distribution per share", minimum=0)


@dataclass(frozen=True)
class Payment:
    """Pay an ex-date entitlement. An explicit final amount can resolve an unknown."""

    event_id: str
    per_share: float | None = None

    def __post_init__(self):
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("A payment needs its ex-date identity")
        if self.per_share is not None:
            _finite(self.per_share, "cash payment per share", minimum=0)


@dataclass(frozen=True)
class ExitEvent:
    """Extinguish stock shares into a claim marked per post-split share at this close."""

    value_per_share: float | None

    def __post_init__(self):
        if self.value_per_share is not None:
            _finite(self.value_per_share, "exit claim mark", minimum=0)


@dataclass(frozen=True)
class Settlement:
    """Actual, verified cash received per stock share extinguished on exit."""

    value_per_share: float

    def __post_init__(self):
        _finite(self.value_per_share, "cash settlement", minimum=0)


@dataclass(frozen=True)
class MarketClose:
    """Identified facts for the ending interval and its execution close.

    Execution prices and eligibility must be observable under the chosen close
    convention. Only deliver an exit or settlement when the account can know
    that event. RF is an ex-post interval return and never sizes today's order.
    Distributions are per post-split share owned into the ex-date.
    """

    session: object
    stock: Quote
    hedge: Quote
    _: KW_ONLY
    series_id: object
    hedge_id: object
    source_id: str
    risk_free: float | None
    cash_lend_rate: float
    cash_debit_rate: float
    short_fee_rate: float
    distributions: tuple[Distribution, ...] = ()
    payments: tuple[Payment, ...] = ()
    exit_event: ExitEvent | None = None
    settlement: Settlement | None = None

    def __post_init__(self):
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("Supply the market facts version")
        if self.series_id == self.hedge_id or None in (self.series_id, self.hedge_id):
            raise ValueError("Distinct stock and hedge identities are required")
        if self.risk_free is not None:
            _finite(self.risk_free, "ending interval RF")
        _finite(self.cash_lend_rate, "cash lending rate")
        _finite(self.cash_debit_rate, "cash debit rate")
        _finite(self.short_fee_rate, "short borrow fee", minimum=0)
        object.__setattr__(self, "distributions", tuple(self.distributions))
        object.__setattr__(self, "payments", tuple(self.payments))


@dataclass(frozen=True)
class ReplayPolicy:
    """One explicitly chosen execution/cost convention for a fixed-notional account.

    The common opening target is committed before replay and held as a standing
    initialization mandate until both legs can trade. A dated final liquidation
    is likewise a standing mandate. All other instructions expire at their close.
    Capital is deposited at the first replay close and financing accrues from
    the following interval. For an outstanding valued claim at nonzero RF,
    shares_only charges the opportunity rate to the ordinary share exposure.
    shares_and_claims also charges it to the prior signed claim mark. Leaving
    this choice open preserves dollar P&L and flags the excess-return result.
    """

    notional: float
    initial_cash: float
    limits: tuple[float, float]
    stock_cost_bps: float
    hedge_cost_bps: float
    exit_hedge: str
    _: KW_ONLY
    initial_ratio: float
    claim_rf: str | None = None

    def __post_init__(self):
        _finite(self.notional, "fixed stock notional")
        if self.notional <= 0:
            raise ValueError("The stock notional must be positive")
        _finite(self.initial_cash, "initial cash")
        lo, hi = self.limits
        _finite(lo, "lower hedge ratio")
        _finite(hi, "upper hedge ratio")
        if lo > hi:
            raise ValueError("Unordered hedge limits")
        object.__setattr__(self, "limits", (lo, hi))
        _finite(self.initial_ratio, "common initial hedge ratio")
        _finite(self.stock_cost_bps, "stock cost in bps", minimum=0)
        _finite(self.hedge_cost_bps, "hedge cost in bps", minimum=0)
        if self.claim_rf not in (None, "shares_only", "shares_and_claims"):
            raise ValueError(
                "Specify shares_only or shares_and_claims for the RF basis of outstanding entitlements"
            )
        if self.exit_hedge not in ("first_tradable_close", "after_settlement"):
            raise ValueError(
                "Specify the hedge closeout policy at permanent stock exit"
            )

    def validate_target(self, target):
        """A delivered target must already satisfy the forming strategy's limits."""
        if target is not None and not self.limits[0] <= target <= self.limits[1]:
            raise ValueError("Instruction target is outside the declared replay limits")

    def clipped(self, ratio):
        return min(max(ratio, self.limits[0]), self.limits[1])


@dataclass(frozen=True)
class Snapshot:
    """Split-adjusted actual shares and cash immediately before closing execution."""

    session: object
    series_id: object
    hedge_id: object
    strategy_id: str
    stock_shares: float
    hedge_shares: float
    cash: float
    initialized: bool
    exited: bool
    settled: bool
    liquidation_due: bool
    _: KW_ONLY
    market: MarketClose
    calendar: "TradingCalendar"
    observation_source_id: str
    policy: ReplayPolicy


@dataclass(frozen=True)
class Instruction:
    """A single close's target and band. An unavailable forecast has no target."""

    signal_session: object
    execution_session: object
    target_session: object | None
    target_ratio: float | None
    band: float
    status: str
    _: KW_ONLY
    series_id: object
    hedge_id: object
    strategy_id: str
    source_id: str
    clock_id: str
    limits: tuple[float, float]

    def __post_init__(self):
        if self.series_id == self.hedge_id or None in (self.series_id, self.hedge_id):
            raise ValueError(
                "An instruction requires separate stock and hedge identities"
            )
        if any(
            not isinstance(s, str) or not s.strip()
            for s in (self.strategy_id, self.source_id, self.clock_id)
        ):
            raise ValueError(
                "An instruction needs its strategy, observation source and clock"
            )
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("Supply instruction availability")
        _finite(self.band, "trading band", minimum=0)
        if len(self.limits) != 2:
            raise ValueError("Declare both instruction limits")
        lo, hi = self.limits
        _finite(lo, "lower instruction limit")
        _finite(hi, "upper instruction limit")
        if lo > hi:
            raise ValueError("Instruction limits are reversed")
        if self.target_ratio is not None:
            _finite(self.target_ratio, "target hedge ratio")
        if (self.target_ratio is not None) != (self.status == "available"):
            raise ValueError("Only an available instruction supplies a target")
        if self.status == "available" and self.target_session is None:
            raise ValueError(
                "An available instruction requires its first return session"
            )


@dataclass(frozen=True)
class Order:
    leg: str
    quantity: float

    def __post_init__(self):
        if self.leg not in ("stock", "hedge"):
            raise ValueError("Unknown order leg")
        _finite(self.quantity, "order size")
        if not self.quantity:
            raise ValueError("Zero is not an order")


@dataclass(frozen=True)
class Fill:
    """Signed stock purchases and hedge short sales are positive."""

    leg: str
    quantity: float
    price: float
    cost: float

    def __post_init__(self):
        Order(self.leg, self.quantity)
        _finite(self.price, "fill price")
        _finite(self.cost, "fill cost", minimum=0)
        if self.price <= 0:
            raise ValueError("A fill requires a positive executable price")


@dataclass(frozen=True)
class ExecutionResult:
    snapshot: Snapshot
    status: str
    orders: tuple[Order, ...]
    fills: tuple[Fill, ...]
