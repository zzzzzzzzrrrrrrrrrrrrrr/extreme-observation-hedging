"""Point-in-time exponentially weighted reference estimator."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from hedging.domain import ObservationHistory, PairSelection
from hedging.reference import ReferenceResult, ReferenceSpecification

from .ew_math import ew_slope, finite_number, integer_count, supported_ew_mass

__all__ = ["ReferenceSettings", "estimate_reference"]


@dataclass(frozen=True, kw_only=True)
class ReferenceSettings:
    """Candidate EW fit with an intercept and a convex slope shrinkage toward one.

    The half-life is measured in market sessions, including missing sessions.
    min_observations requires both that many admitted pairs and at least the
    EW weight mass of that many consecutive pairs. Missing/excluded sessions
    decay mass, so a stale or concentrated history can become unavailable.
    The shrunk slope is (1 - shrinkage) * weighted_OLS + shrinkage.
    """

    half_life: float
    min_observations: int
    shrinkage: float

    def __post_init__(self):
        if not finite_number(self.half_life) or self.half_life <= 0:
            raise ValueError("half_life must be finite and positive")
        if not integer_count(self.min_observations) or self.min_observations < 2:
            raise ValueError("min_observations must be an integer of at least two")
        if not finite_number(self.shrinkage) or not 0 <= self.shrinkage <= 1:
            raise ValueError("shrinkage must be between zero and one")


def _fit_one(rows, settings):
    # Rows include every market session. The same mask enters both EW moments.
    used = rows["update_applied"]
    market = rows["market_excess"].where(used)
    stock = rows["stock_excess"].where(used)
    options = dict(
        halflife=settings.half_life,
        min_periods=settings.min_observations,
        adjust=True,
        ignore_na=False,
    )
    market_ew, stock_ew = market.ewm(**options), stock.ewm(**options)
    beta, variance_x, covariance = ew_slope(market_ew, stock, settings.shrinkage)
    mean_x = market_ew.mean()
    alpha = stock_ew.mean() - beta * mean_x
    variance_y = stock_ew.var(bias=True)
    cross = 2 * beta * covariance
    fitted = beta.pow(2) * variance_x
    variance_e = variance_y - cross + fitted
    roundoff = 16 * np.finfo(float).eps * (variance_y + cross.abs() + fitted)
    scale = variance_e.mask(variance_e.abs() <= roundoff, 0.0).pow(0.5)

    # Conditional iid plug-in SE. For OLS with normalized weights w, the
    # squared slope coefficients sum to sum(w² * (x - mean_x)²) / var(x)².
    # Squaring the exponential weights halves their half-life.
    halflife = settings.half_life
    weights = used.astype(float)
    weight_sum = weights.ewm(halflife=halflife).sum()
    square_sum = weights.ewm(halflife=halflife / 2).sum()
    squared_weights = market.ewm(halflife=halflife / 2, ignore_na=False)
    distance = squared_weights.var(bias=True) + (squared_weights.mean() - mean_x).pow(2)
    weight_ratio = (square_sum.pow(0.5) / weight_sum).where(used).ffill()
    beta_se = (1 - settings.shrinkage) * scale * weight_ratio * distance.pow(0.5)
    beta_se = beta_se.div(variance_x.where(variance_x > 0))

    count = used.cumsum()
    supported = supported_ew_mass(
        weight_sum, settings.half_life, settings.min_observations
    )
    state = pd.Series(
        np.select(
            [count < settings.min_observations, ~supported, beta.isna()],
            [
                "insufficient_history",
                "insufficient_recent_history",
                "no_market_variation",
            ],
            default="ready",
        ),
        index=rows.index,
    )
    # Publication readiness does not alter any admitted update or fitted moment.
    alpha, beta, scale, beta_se = (
        value.where(supported) for value in (alpha, beta, scale, beta_se)
    )
    result = rows.assign(
        alpha_before=alpha.shift(),
        beta_before=beta.shift(),
        scale_before=scale.shift(),
        beta_se_before=beta_se.shift(),
        prior_status=state.shift(fill_value="insufficient_history"),
        alpha_after=alpha,
        beta_after=beta,
        scale_after=scale,
        after_status=state,
        update_count=count,
    )
    result["residual"] = (
        rows["stock_excess"]
        - result["alpha_before"]
        - result["beta_before"] * rows["market_excess"]
    ).where(rows["residual_selected"])
    result["residual_status"] = np.select(
        [
            ~rows["paired_return_available"],
            ~rows["residual_selected"],
            result["beta_before"].isna(),
        ],
        ["unavailable_pair", "excluded_by_rule", "prior_unavailable"],
        default="measured",
    )
    result["update_status"] = np.select(
        [~rows["paired_return_available"], ~used],
        ["unavailable_pair", "excluded_by_rule"],
        default="applied",
    )
    return result


def estimate_reference(
    history: ObservationHistory,
    settings: ReferenceSettings,
    *,
    residual_selection: PairSelection,
    update_selection: PairSelection,
    start,
    end,
) -> ReferenceResult:
    """Start empty at start; consume each selected pair at its own ending close.

    Both endpoints must be sessions. The output retains all expected rows on
    this interval. A first release after its interval's close never backfills a
    historical residual or update. Skipping an update carries the fitted
    moments but decays support. Coefficients are published only with at least
    the EW mass of min_observations consecutive pairs; admitted warm-up and
    recovery pairs still update every moment before publication is ready.
    Alpha and residual scale use decimal excess-return units. Scale is the EW
    population RMS of fitted errors around the *shrunk* regression line.
    A zero scale permits a residual, but cannot standardize it.
    """
    calendar = history.calendar
    next_session = calendar.shift(end, 1)
    history = history.restrict(start, end)
    start, end = calendar.label(start), calendar.label(end)
    rows = history.at_session_closes()
    rows["residual_selected"] = residual_selection.mask(rows)
    rows["update_applied"] = update_selection.mask(rows)
    fitted = pd.concat(
        [
            _fit_one(group, settings)
            for _, group in rows.groupby("series_id", sort=False)
        ],
        ignore_index=True,
    )
    return ReferenceResult(
        fitted,
        history,
        start,
        end,
        ReferenceSpecification(
            "ew-intercept-shrinkage/v2",
            {**asdict(settings), "readiness": "complete-minimum-ew-mass/v1"},
        ),
        residual_selection,
        update_selection,
        next_session,
    )
