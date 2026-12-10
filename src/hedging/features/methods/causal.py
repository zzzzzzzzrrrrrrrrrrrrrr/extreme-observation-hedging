"""Default causal features computed from observable EW reference rows."""

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
import pandas as pd

from hedging.features import FEATURE_COLUMNS
from hedging.reference import ReferenceResult
from hedging.reference.methods.ew_math import (
    ew_slope,
    finite_number,
    integer_count,
)

__all__ = [
    "FeatureSettings",
    "build_features",
    "build_features_dense",
    "build_lagged_market_feature",
]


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


def _feature_values(rows, feature):
    z = {
        name: rows[name] for name in ("beta_before", "beta_se_before", "market_excess")
    }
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
    corr = e.shift(1).rolling(**rolling).corr(e.shift(2), pairwise=False)
    z["residual_lag1_corr"] = corr.where(np.isfinite(corr)).clip(-1, 1)
    z["market_residual_product"] = rows["market_excess"] * e

    selected = rows["update_applied"]
    x, y = rows["market_excess"].where(selected), rows["stock_excess"].where(selected)
    slopes = []
    for speed in (feature.fast_half_life, feature.slow_half_life):
        x_ew = x.ewm(halflife=speed, min_periods=feature.min_periods, ignore_na=False)
        slope, _, _ = ew_slope(x_ew, y, feature.beta_shrinkage)
        slopes.append(slope)
    z["fast_minus_slow_beta"] = (slopes[0] - slopes[1]).shift()
    return z


def _features_one(rows, feature):
    result = rows[["series_id", "session"]].copy()
    for name, values in _feature_values(rows, feature).items():
        result[name] = values
    return result[["series_id", "session", *FEATURE_COLUMNS]]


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


def build_features_dense(
    reference: Mapping[str, np.ndarray],
    settings: FeatureSettings,
    *,
    allow_missing: bool = False,
) -> np.ndarray:
    """Batch default features from dense reference arrays using the keyed arithmetic.

    Each input has shape [family, path, session], on a complete ordered grid.
    By default returns must be finite and every update admitted. With
    allow_missing=True, NaN stocks retain their calendar positions and their
    update mask must match observed returns. Unavailable prior estimates remain
    NaN. The final output axis follows FEATURE_COLUMNS; is_extreme is
    represented numerically by 0/1/NaN. Callers choose the reference producer.
    """
    columns = (
        "beta_before",
        "beta_se_before",
        "market_excess",
        "stock_excess",
        "residual",
        "scale_before",
        "update_applied",
    )
    values = {name: np.asarray(reference[name]) for name in columns}
    shape = values["market_excess"].shape
    if not isinstance(allow_missing, bool):
        raise ValueError("allow_missing must be a boolean")
    if (
        len(shape) != 3
        or min(shape) == 0
        or any(value.shape != shape for value in values.values())
        or any(np.isinf(value).any() for value in values.values())
        or not np.isfinite(values["market_excess"]).all()
        or (not allow_missing and not np.isfinite(values["stock_excess"]).all())
        or values["update_applied"].dtype != bool
        or not np.array_equal(
            values["update_applied"], np.isfinite(values["stock_excess"])
        )
    ):
        raise ValueError(
            "Require aligned complete dense reference arrays with all updates admitted"
        )
    families, paths, sessions = shape
    rows = {
        name: pd.DataFrame(value.transpose(2, 0, 1).reshape(sessions, -1))
        for name, value in values.items()
    }
    features = _feature_values(rows, settings)
    result = np.stack(
        [
            features[name].to_numpy(dtype=float, na_value=np.nan)
            for name in FEATURE_COLUMNS
        ],
        axis=-1,
    )
    return (
        result.reshape(sessions, families, paths, len(FEATURE_COLUMNS))
        .transpose(1, 2, 0, 3)
        .copy()
    )


def build_lagged_market_feature(reference: ReferenceResult) -> pd.DataFrame:
    """Return the preceding market session's absolute excess return, keyed by stock.

    Require the complete reference clock so missing market returns remain gaps
    rather than shifting the last observed value across an absent session.
    """
    history = reference.source_history
    clock = history.calendar
    sessions = clock.sessions[
        clock.position(reference.start) : clock.position(reference.end) + 1
    ]
    rows = reference.rows[["series_id", "session", "market_excess"]].copy()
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
        result = group[["series_id", "session"]].copy()
        result["lagged_abs_market"] = group.market_excess.shift().abs()
        frames.append(result)
    return pd.concat(frames, ignore_index=True)
