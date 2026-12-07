"""Compose the original nine causal reference features with the Step 8 extension."""

import pandas as pd

from hedging.features.methods.causal import FeatureSettings, build_features
from hedging.models.methods.step8_features import step8_features

_BASE_SETTINGS = FeatureSettings(
    lookback_sessions=20,
    min_periods=20,
    fast_half_life=21,
    slow_half_life=126,
    beta_shrinkage=0,
    event_threshold=3,
)


def features_from_reference(reference, *, include_robust=True):
    """Compute the baseline once, then apply the same extension on real or simulated data."""
    base = build_features(reference, _BASE_SETTINGS)
    original = {key: group for key, group in base.groupby("series_id", sort=False)}
    return pd.concat(
        [
            step8_features(
                rows.sort_values("session"),
                base=original[sid],
                include_robust=include_robust,
            )
            for sid, rows in reference.rows.groupby("series_id", sort=False)
        ],
        ignore_index=True,
    )
