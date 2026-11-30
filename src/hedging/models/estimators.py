"""Independent complete-case baselines for simulated mechanism and beta targets.

The caller versions each fitted model, including its predictor subset and fitted
standardization, under model_id. Regularization is relative to mean weighted
loss. Scaling all sample weights by a common constant leaves a fit unchanged.
"""

from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING
import warnings

import numpy as np
import pandas as pd

from hedging.mechanisms import MECHANISMS
from .contracts import (
    Experiment,
    ExpertLevels,
    Forecasts,
    Probabilities,
    Signals,
    _NamedPrior,
    check_prediction_spec,
    forecast_grid,
    observable_matrix,
    probability_vector,
)

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

__all__ = [
    "FittedClassifier",
    "FittedExperts",
    "FittedDirect",
    "fit_classifier",
    "fit_experts",
    "fit_direct",
]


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
    x = observable_matrix(population.features, predictors)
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


@dataclass(frozen=True)
class FittedClassifier:
    experiment: Experiment
    training_population_id: str
    model_id: str
    predictors: tuple[str, ...]
    regularization: float
    model: "Pipeline"
    training_prior: dict
    admitted: pd.DataFrame

    def __post_init__(self):
        object.__setattr__(self, "training_prior", _NamedPrior(self.training_prior))

    def predict(self, signals: Signals) -> Probabilities:
        """Publish raw named probabilities for every signal, including quiet dates."""
        check_prediction_spec(self.experiment, signals)
        x = observable_matrix(signals.rows, self.predictors)
        valid = np.isfinite(x).all(axis=1)
        rows = signals.rows[["series_id", "session"]].rename(
            columns={"session": "signal_session"}
        )
        rows["status"] = np.where(valid, "available", "missing_features")
        rows[list(MECHANISMS)] = np.nan
        if valid.any():
            # The estimator uses its own class order (typically alphabetical).
            rows.loc[valid, list(self.model.classes_)] = self.model.predict_proba(
                x[valid]
            )
        return Probabilities(
            signals,
            self.experiment,
            self.model_id,
            rows,
            self.training_prior,
            training_population_id=self.training_population_id,
        )


def fit_classifier(
    population, *, predictors, regularization, model_id
) -> FittedClassifier:
    """Fit multinomial logistic NLL plus one-half the L2 penalty on slopes."""
    from sklearn.linear_model import LogisticRegression

    predictors = tuple(predictors)
    x, labels, weights, complete = _fit_inputs(
        population, predictors, regularization, model_id
    )
    prior = _prior(labels[complete], weights[complete])
    if min(prior.values()) <= 0:
        raise ValueError(
            "All four mechanisms need positive classifier training support"
        )
    estimator = LogisticRegression(
        C=1.0 / regularization, solver="lbfgs", tol=1e-10, max_iter=1000
    )
    model = _fit_scaled(estimator, x[complete], labels[complete], weights[complete])
    return FittedClassifier(
        population.experiment,
        population.population_id,
        model_id,
        predictors,
        regularization,
        model,
        prior,
        _admitted(population, complete, weights[complete]),
    )


def _horizon_labels(population, complete, horizon):
    targets = population.targets
    level = targets[f"future_beta_{horizon}"].to_numpy(dtype=float, na_value=np.nan)
    available = targets[f"beta_available_{horizon}"].to_numpy(dtype=bool)
    if np.isinf(level).any() or not np.array_equal(available, np.isfinite(level)):
        raise ValueError("Future levels must agree with target availability")
    return complete & available, level


def _prediction_grid(signals, predictors, experiment):
    check_prediction_spec(experiment, signals)
    grid = forecast_grid(signals)
    signal_keys = pd.MultiIndex.from_frame(signals.rows[["series_id", "session"]])
    grid_keys = pd.MultiIndex.from_frame(grid[["series_id", "signal_session"]])
    positions = signal_keys.get_indexer(grid_keys)
    x = observable_matrix(signals.rows, predictors)[positions]
    on_clock = grid["status"].eq("available")
    grid.loc[on_clock & ~np.isfinite(x).all(axis=1), "status"] = "missing_features"
    return grid, x, positions


@dataclass(frozen=True)
class FittedExperts:
    experiment: Experiment
    training_population_id: str
    model_id: str
    predictors: tuple[str, ...]
    regularization: float
    heads: dict
    admitted: dict

    def predict(self, signals: Signals) -> ExpertLevels:
        """Add each fitted correction to the same signal's reference beta exactly once."""
        grid, x, positions = _prediction_grid(signals, self.predictors, self.experiment)
        anchor = observable_matrix(signals.rows, ("beta_before",))[positions, 0]
        grid.loc[grid.target_session.notna() & ~np.isfinite(anchor), "status"] = (
            "missing_reference"
        )
        grid[list(MECHANISMS)] = np.nan
        for (horizon, state), head in self.heads.items():
            mask = (
                grid["status"].eq("available") & grid["horizon"].eq(horizon)
            ).to_numpy()
            if head is not None and mask.any():
                grid.loc[mask, state] = anchor[mask] + head.predict(x[mask])
        no_head = grid[list(MECHANISMS)].isna().all(axis=1)
        grid.loc[grid["status"].eq("available") & no_head, "status"] = "missing_expert"
        return ExpertLevels(
            signals,
            self.experiment,
            self.model_id,
            grid,
            training_population_id=self.training_population_id,
        )


def fit_experts(population, *, predictors, regularization, model_id) -> FittedExperts:
    """Fit eight independent standardized ridge heads to future beta minus beta_before."""
    predictors = tuple(predictors)
    x, labels, weights, complete = _fit_inputs(
        population, predictors, regularization, model_id
    )
    heads, admitted = {}, {}
    anchor = observable_matrix(population.features, ("beta_before",))[:, 0]
    reference = population.targets.reference_available.to_numpy(dtype=bool)
    if not np.array_equal(reference, np.isfinite(anchor)):
        raise ValueError(
            "Reference beta must agree with correction-target availability"
        )
    for horizon in (2, 3):
        ready, level = _horizon_labels(population, complete & reference, horizon)
        for state in MECHANISMS:
            mask = ready & (labels == state)
            key = (horizon, state)
            admitted[key] = _admitted(population, mask, weights[mask], horizon)
            heads[key] = (
                _ridge(
                    x[mask], level[mask] - anchor[mask], weights[mask], regularization
                )
                if (weights[mask] > 0).any()
                else None
            )
    return FittedExperts(
        population.experiment,
        population.population_id,
        model_id,
        predictors,
        regularization,
        heads,
        admitted,
    )


@dataclass(frozen=True)
class FittedDirect:
    experiment: Experiment
    training_population_id: str
    model_id: str
    predictors: tuple[str, ...]
    regularization: float
    heads: dict
    base_priors: dict
    target_prior: dict
    target_prior_id: str
    admitted: dict

    def __post_init__(self):
        object.__setattr__(self, "target_prior", _NamedPrior(self.target_prior))
        object.__setattr__(
            self,
            "base_priors",
            {h: _NamedPrior(v) for h, v in self.base_priors.items()},
        )

    def predict(self, signals: Signals) -> Forecasts:
        """Publish unclipped levels on the same forecast grid as the state method."""
        grid, x, _ = _prediction_grid(signals, self.predictors, self.experiment)
        grid["beta_level"] = np.nan
        for horizon, head in self.heads.items():
            mask = (
                grid["status"].eq("available") & grid["horizon"].eq(horizon)
            ).to_numpy()
            if mask.any():
                grid.loc[mask, "beta_level"] = head.predict(x[mask])
        return Forecasts(
            signals,
            self.experiment,
            self.model_id,
            grid,
            {
                "direct_model": self.model_id,
                "target_prior_id": self.target_prior_id,
                "target_prior": dict(self.target_prior),
                "training_population_id": self.training_population_id,
            },
        )


def fit_direct(
    population, *, predictors, regularization, model_id, target_prior, target_prior_id
) -> FittedDirect:
    """Fit horizon-specific beta levels using mean target-weighted MSE plus L2."""
    predictors = tuple(predictors)
    x, labels, weights, complete = _fit_inputs(
        population, predictors, regularization, model_id
    )
    if not isinstance(target_prior_id, str) or not target_prior_id.strip():
        raise ValueError("Supply the target prior ID")
    target = dict(zip(MECHANISMS, probability_vector(target_prior), strict=True))
    heads, priors, admitted = {}, {}, {}
    for horizon in (2, 3):
        ready, level = _horizon_labels(population, complete, horizon)
        prior = _prior(labels[ready], weights[ready])
        if any(target[s] > 0 and prior[s] == 0 for s in MECHANISMS):
            raise ValueError(
                f"Horizon {horizon} lacks support for a positive target class"
            )
        base = weights[ready]
        effective = np.zeros_like(base)
        # Normalized base_weight * target_s / prior_s, without forming a huge
        # class ratio or overflowing the sum of admissible base weights.
        for state, mass in target.items():
            if mass > 0:
                members = labels[ready] == state
                effective[members] = _unit_weights(base[members]) * mass
        heads[horizon] = _ridge(x[ready], level[ready], effective, regularization)
        priors[horizon] = prior
        admitted[horizon] = _admitted(population, ready, effective, horizon)
    return FittedDirect(
        population.experiment,
        population.population_id,
        model_id,
        predictors,
        regularization,
        heads,
        priors,
        target,
        target_prior_id,
        admitted,
    )
