"""Weighting, input admission and numerical fitting shared by the initial baselines."""

from numbers import Real
import warnings

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from .contracts import check_prediction_spec, forecast_grid, observable_matrix


def _unit_weights(weights):
    if not len(weights) or weights.max() <= 0:
        raise ValueError("No positive training weight on the admitted windows")
    scaled = weights / weights.max()
    return scaled / scaled.sum()


def _prior(labels, weights):
    unit = _unit_weights(weights)
    return {state: float(unit[labels == state].sum()) for state in MECHANISMS}


def _fit_inputs(population, predictors, regularization, model_id):
    if (
        population.role != "training"
        or not population.targets["split"].eq("training").all()
    ):
        raise ValueError("Parameter fitting requires the training role")
    population.verify()
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Supply the versioned fitted model ID")
    if (
        isinstance(regularization, bool)
        or not isinstance(regularization, Real)
        or not np.isfinite(regularization)
        or regularization <= 0
    ):
        raise ValueError(
            "Supply positive finite regularization on the mean weighted loss"
        )
    x = observable_matrix(
        population.features, predictors, feature_columns=population.feature_columns
    )
    weights = population.weights.to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Training weights must be finite and nonnegative")
    labels = population.targets["mechanism"].to_numpy()
    labeled = population.targets["class_available"].to_numpy(dtype=bool)
    if not np.isin(labels[labeled], MECHANISMS).all():
        raise ValueError("Training labels must use the named N/O/V/B states")
    complete = np.isfinite(x).all(axis=1) & labeled
    return x, labels, weights, complete


def _fit_scaled(estimator, x, y, weights):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    positive = weights > 0
    unit = _unit_weights(weights[positive])
    pipeline = Pipeline([("standardize", StandardScaler()), ("estimate", estimator)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(
            x[positive],
            y[positive],
            standardize__sample_weight=unit,
            estimate__sample_weight=unit,
        )
    return pipeline


def _ridge(x, y, weights, regularization):
    from sklearn.linear_model import Ridge

    return _fit_scaled(Ridge(alpha=regularization, solver="svd"), x, y, weights)


def _admitted(population, mask, effective, horizon=None):
    audit = population.audit.loc[mask].copy()
    targets = population.targets.loc[mask]
    audit["mechanism"] = targets["mechanism"]
    audit["base_weight"] = population.weights.loc[mask]
    audit["effective_weight"] = effective
    if horizon is not None:
        audit["horizon"] = horizon
        audit["target_session"] = targets[f"target_session_{horizon}"]
        audit["future_beta"] = targets[f"future_beta_{horizon}"]
        audit["beta_before"] = population.features.loc[mask, "beta_before"]
    return audit.reset_index(drop=True)


def _horizon_labels(population, complete, horizon):
    targets = population.targets
    level = targets[f"future_beta_{horizon}"].to_numpy(dtype=float, na_value=np.nan)
    available = targets[f"beta_available_{horizon}"].to_numpy(dtype=bool)
    if np.isinf(level).any() or not np.array_equal(available, np.isfinite(level)):
        raise ValueError("Future levels must agree with target availability")
    return complete & available, level


def _prediction_grid(signals, predictors, experiment, feature_columns):
    check_prediction_spec(experiment, signals, feature_columns=feature_columns)
    grid = forecast_grid(signals)
    signal_keys = pd.MultiIndex.from_frame(signals.rows[["series_id", "session"]])
    grid_keys = pd.MultiIndex.from_frame(grid[["series_id", "signal_session"]])
    positions = signal_keys.get_indexer(grid_keys)
    x = observable_matrix(signals.rows, predictors, feature_columns=feature_columns)[
        positions
    ]
    on_clock = grid["status"].eq("available")
    grid.loc[on_clock & ~np.isfinite(x).all(axis=1), "status"] = "missing_features"
    return grid, x, positions
