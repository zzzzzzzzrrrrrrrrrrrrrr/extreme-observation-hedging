"""Weighted multinomial logistic baseline for the named mechanisms."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from ._fitting import _admitted, _fit_inputs, _fit_scaled, _prior
from .contracts import (
    Experiment,
    Probabilities,
    Signals,
    _NamedPrior,
    check_prediction_spec,
    observable_matrix,
)

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline
    from .training import TrainingPopulation

__all__ = ["fit_classifier", "FittedClassifier"]


@dataclass(frozen=True)
class FittedClassifier:
    experiment: Experiment
    training_population_id: str
    model_id: str
    predictors: tuple[str, ...]
    regularization: float
    model: "Pipeline"
    training_prior: Mapping[str, float]
    admitted: pd.DataFrame
    feature_columns: tuple[str, ...] = field(kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "training_prior", _NamedPrior(self.training_prior))

    def predict(self, signals: Signals) -> Probabilities:
        """Publish raw named probabilities for every signal, including quiet dates."""
        check_prediction_spec(
            self.experiment, signals, feature_columns=self.feature_columns
        )
        x = observable_matrix(
            signals.rows, self.predictors, feature_columns=self.feature_columns
        )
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
    population: "TrainingPopulation",
    *,
    predictors: Iterable[str],
    regularization: float,
    model_id: str,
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
        feature_columns=population.feature_columns,
    )
