"""Default causal features computed from observable EW reference rows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hedging.features import FEATURE_COLUMNS
from hedging.reference import ReferenceResult
from hedging.reference.methods.ew_math import (
    ew_slope,
    finite_number,
    integer_count,
    supported_ew_mass,
)

__all__ = ["FeatureSettings", "build_features"]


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
            integer_count(self.min_periods)
            and integer_count(self.lookback_sessions)
            and 2 <= self.min_periods <= self.lookback_sessions
        ):
            raise ValueError("Require integer 2 <= min_periods <= lookback_sessions")
        if not (
            finite_number(self.fast_half_life)
            and finite_number(self.slow_half_life)
            and 0 < self.fast_half_life < self.slow_half_life
        ):
            raise ValueError("Require finite 0 < fast_half_life < slow_half_life")
        if not finite_number(self.beta_shrinkage) or not 0 <= self.beta_shrinkage <= 1:
            raise ValueError("beta_shrinkage must be between zero and one")
        if not finite_number(self.event_threshold) or self.event_threshold <= 0:
            raise ValueError("event_threshold must be finite and positive")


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
        slope, _, _ = ew_slope(x_ew, y, feature.beta_shrinkage)
        mass = selected.astype(float).ewm(halflife=speed).sum()
        slopes.append(slope.where(supported_ew_mass(mass, speed, feature.min_periods)))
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
    Each slope also requires its own EW mass of min_periods consecutive pairs.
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
    columns = [
        "series_id",
        "session",
        "beta_before",
        "beta_se_before",
        "market_excess",
        "stock_excess",
        "residual",
        "scale_before",
        "update_applied",
    ]
    rows = reference.rows.loc[:, columns].copy()
    rows.attrs.clear()
    groups = rows.groupby("series_id", sort=False, dropna=False)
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
