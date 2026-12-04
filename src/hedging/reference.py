"""Point-in-time EW reference regression and observable candidate features."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from hedging.domain import ObservationHistory, PairSelection

__all__ = [
    "ReferenceSettings",
    "ReferenceSpecification",
    "FeatureSettings",
    "ReferenceResult",
    "FEATURE_COLUMNS",
    "ENGINEERED_FEATURE_COLUMNS",
    "estimate_reference",
    "build_features",
    "build_engineered_features",
]


def _finite(value):
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_))
        and np.isfinite(value)
    )


def _count(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


@dataclass(frozen=True, kw_only=True)
class ReferenceSettings:
    """Candidate EW fit with an intercept and a convex slope shrinkage toward one.

    The half-life is measured in market sessions, including missing sessions.
    min_observations counts pairs admitted by the update rule since start.
    The shrunk slope is (1 - shrinkage) * weighted_OLS + shrinkage.
    """

    half_life: float
    min_observations: int
    shrinkage: float

    def __post_init__(self):
        if not _finite(self.half_life) or self.half_life <= 0:
            raise ValueError("half_life must be finite and positive")
        if not _count(self.min_observations) or self.min_observations < 2:
            raise ValueError("min_observations must be an integer of at least two")
        if not _finite(self.shrinkage) or not 0 <= self.shrinkage <= 1:
            raise ValueError("shrinkage must be between zero and one")


@dataclass(frozen=True, kw_only=True)
class FeatureSettings:
    """Explicit session lookback, minimum valid values/pairs, EW speeds and cutoff."""

    lookback_sessions: int
    min_periods: int
    fast_half_life: float
    slow_half_life: float
    event_threshold: float
    beta_shrinkage: float

    def __post_init__(self):
        if not (
            _count(self.min_periods)
            and _count(self.lookback_sessions)
            and 2 <= self.min_periods <= self.lookback_sessions
        ):
            raise ValueError("Require integer 2 <= min_periods <= lookback_sessions")
        if not (
            _finite(self.fast_half_life)
            and _finite(self.slow_half_life)
            and 0 < self.fast_half_life < self.slow_half_life
        ):
            raise ValueError("Require finite 0 < fast_half_life < slow_half_life")
        if not _finite(self.beta_shrinkage) or not 0 <= self.beta_shrinkage <= 1:
            raise ValueError("beta_shrinkage must be between zero and one")
        if not _finite(self.event_threshold) or self.event_threshold <= 0:
            raise ValueError("event_threshold must be finite and positive")


@dataclass(frozen=True)
class ReferenceSpecification:
    """Estimator identity and copied scalar parameters, independent of its algorithm."""

    method_id: str
    parameters: Mapping[str, str | int | float | bool | None]

    def __post_init__(self):
        if not isinstance(self.method_id, str) or not self.method_id.strip():
            raise ValueError("Declare a versioned reference method")
        parameters = dict(self.parameters)
        if any(
            not isinstance(k, str)
            or not k.strip()
            or (v is not None and not isinstance(v, (str, int, float, bool)))
            for k, v in parameters.items()
        ):
            raise ValueError("Reference parameters require named scalar values")
        object.__setattr__(self, "parameters", parameters)


@dataclass(frozen=True)
class ReferenceResult:
    """Sequential rows and authorized history. next_session is schedule only."""

    rows: pd.DataFrame
    source_history: ObservationHistory
    start: object
    end: object
    specification: ReferenceSpecification
    residual_selection: PairSelection
    update_selection: PairSelection
    next_session: object | None = None

    @property
    def market_id(self):
        return self.source_history.market_id


def _slope(market_ew, stock, shrinkage):
    variance = market_ew.var(bias=True)
    covariance = market_ew.cov(stock, bias=True)
    ols = covariance.div(variance.where(variance > 0))
    return (1 - shrinkage) * ols + shrinkage, variance, covariance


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
    beta, variance_x, covariance = _slope(market_ew, stock, settings.shrinkage)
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
    state = pd.Series(
        np.select(
            [count < settings.min_observations, beta.isna()],
            ["insufficient_history", "no_market_variation"],
            default="ready",
        ),
        index=rows.index,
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
    historical residual or update. Skipping an update carries the prior fit;
    an admitted warm-up pair updates the moments before coefficients are ready.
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
        ReferenceSpecification("ew-intercept-shrinkage/v1", asdict(settings)),
        residual_selection,
        update_selection,
        next_session,
    )


FEATURE_COLUMNS = (
    "beta_before",
    "beta_se_before",
    "standardized_residual",
    "market_excess",
    "residual_lag1_corr",
    "market_residual_product",
    "market_volatility",
    "fast_minus_slow_beta",
    "is_extreme",
)


def _features_one(rows, feature):
    z = rows[
        ["series_id", "session", "beta_before", "beta_se_before", "market_excess"]
    ].copy()
    e = rows["residual"]
    z["standardized_residual"] = e.div(
        rows["scale_before"].where(rows["scale_before"] > 0)
    )
    z["is_extreme"] = (
        z["standardized_residual"]
        .abs()
        .gt(feature.event_threshold)
        .astype("boolean")
        .where(z["standardized_residual"].notna())
    )
    rolling = dict(window=feature.lookback_sessions, min_periods=feature.min_periods)
    z["market_volatility"] = rows["market_excess"].shift().rolling(**rolling).std()
    corr = e.shift(1).rolling(**rolling).corr(e.shift(2))
    z["residual_lag1_corr"] = corr.where(np.isfinite(corr)).clip(-1, 1)
    z["market_residual_product"] = rows["market_excess"] * e

    selected = rows["update_applied"]
    x, y = rows["market_excess"].where(selected), rows["stock_excess"].where(selected)
    slopes = []
    for speed in (feature.fast_half_life, feature.slow_half_life):
        x_ew = x.ewm(halflife=speed, min_periods=feature.min_periods, ignore_na=False)
        slope, _, _ = _slope(x_ew, y, feature.beta_shrinkage)
        slopes.append(slope)
    z["fast_minus_slow_beta"] = (slopes[0] - slopes[1]).shift()
    return z[["series_id", "session", *FEATURE_COLUMNS]]


def build_features(
    reference: ReferenceResult, settings: FeatureSettings
) -> pd.DataFrame:
    """Return only identifiers and the observable FEATURE_COLUMNS at each signal close.

    Today's residual and market excess return provide the standardized residual,
    joint product and strict absolute-threshold event. Past market variation is
    the sample SD over preceding market sessions. Residual persistence uses valid
    adjacent residual pairs ending within those same past sessions. A missing
    session breaks its lag pairs. Fast and slow EW slopes both end at t-1 and
    use the observed update mask and the feature settings min_periods and beta_shrinkage.
    beta_se_before is the prior slope's conditional iid plug-in standard error;
    it is a candidate precision feature. Unavailable inputs retain missing values.
    """
    # Restored or independently produced reference rows can arrive out of order.
    # Every expected session must still exist so lags cannot jump over gaps.
    history = reference.source_history
    clock = history.calendar
    sessions = clock.sessions[
        clock.position(reference.start) : clock.position(reference.end) + 1
    ]
    groups = reference.rows.groupby("series_id", sort=False, dropna=False)
    if set(groups.indices) != set(history.series_ids):
        raise ValueError("Reference rows must cover the expected series")
    frames = []
    for series_id in history.series_ids:
        group = groups.get_group(series_id).sort_values("session")
        if not pd.Index(group["session"]).equals(sessions):
            raise ValueError(
                "Reference rows must cover each expected session exactly once"
            )
        frames.append(_features_one(group, settings))
    return pd.concat(frames, ignore_index=True)


ENGINEERED_FEATURE_COLUMNS = (
    *FEATURE_COLUMNS,
    "rms5_ratio",
    "rms20_ratio",
    "rms5_to_rms20",
    "std_mkt_resid_prod_5d",
    "std_mkt_resid_prod_10d",
    "abs_market_z",
    "resid_peak_to_rms_5d",
    "r2_20_minus_126",
    "upside_beta_126",
    "downside_beta_126",
)


def build_engineered_features(
    reference: ReferenceResult, settings: FeatureSettings
) -> pd.DataFrame:
    """Append ten dimensionless close-time features to the unmodified default delivery.

    Missing denominators and insufficient history stay missing. Return regressions
    use authorized stock/market update pairs. All windows count market sessions.
    """
    base = build_features(reference, settings)
    observed = reference.rows.set_index(["series_id", "session"], verify_integrity=True)
    parts = []
    for series_id, z in base.groupby("series_id", sort=False):
        z = z.copy()
        rows = observed.loc[series_id].reindex(z.session).set_axis(z.index)
        residual = rows.residual
        scale = rows.scale_before.where(rows.scale_before > 0)
        prior_energy = residual.shift(1).pow(2)
        z["rms5_ratio"] = prior_energy.rolling(5).mean().pow(0.5) / scale
        z["rms20_ratio"] = prior_energy.rolling(20).mean().pow(0.5) / scale
        z["rms5_to_rms20"] = z.rms5_ratio / z.rms20_ratio.where(z.rms20_ratio > 0)

        # The scale of each day's market shock is known at the preceding close.
        market_z = z.market_excess / z.market_volatility.where(z.market_volatility > 0)
        u = z.standardized_residual
        score = market_z * u
        z["std_mkt_resid_prod_5d"] = score.rolling(5).mean()
        z["std_mkt_resid_prod_10d"] = score.rolling(10).mean()
        z["abs_market_z"] = market_z.abs()
        rms_u = u.pow(2).rolling(5).mean().pow(0.5)
        z["resid_peak_to_rms_5d"] = u.abs().rolling(5).max() / rms_u.where(rms_u > 0)

        x = rows.market_excess.where(rows.update_applied)
        y = rows.stock_excess.where(rows.update_applied)

        def r_squared(window):
            corr = x.rolling(window).corr(y)
            return corr.where(np.isfinite(corr)).clip(-1, 1).pow(2)

        z["r2_20_minus_126"] = r_squared(20) - r_squared(126)
        for name, side in (("upside_beta_126", x > 0), ("downside_beta_126", x < 0)):
            # Filter within the trailing calendar window, not the last 126 sign-days.
            selected_x = x.where(side)
            window_x = selected_x.rolling(126, min_periods=20)
            variance = window_x.var()
            slope = window_x.cov(y.where(side)) / variance.where(variance > 0)
            z[name] = slope.where(np.arange(len(z)) >= 125)
        parts.append(z)
    return pd.concat(parts, ignore_index=True)
