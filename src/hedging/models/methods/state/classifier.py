"""Classifier admission, fitting and named probability delivery."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from .._fitting import _admitted, _fit_inputs, _prior
from .protocols import ClassifierAlgorithm, ClassifierPredictor
from hedging.models.api import (
    Experiment,
    Probabilities,
    Signals,
    check_prediction_spec,
    observable_matrix,
)

from hedging.models.api.probabilities import NamedPrior

if TYPE_CHECKING:
    from hedging.models.training import TrainingPopulation

__all__ = ["fit_classifier", "FittedClassifier"]


@dataclass(frozen=True)
class FittedClassifier:
    experiment: Experiment
    training_population_id: str
    model_id: str
    predictors: tuple[str, ...]
    algorithm: ClassifierAlgorithm
    _predictor: ClassifierPredictor
    training_prior: Mapping[str, float]
    admitted: pd.DataFrame
    feature_columns: tuple[str, ...] = field(kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "training_prior", NamedPrior(self.training_prior))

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
            probabilities = self._predictor.predict(x[valid])
            if set(probabilities) != set(MECHANISMS):
                raise ValueError("Classifier predictions must name all N/O/V/B states")
            rows.loc[valid, list(MECHANISMS)] = np.column_stack(
                [probabilities[state] for state in MECHANISMS]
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
    algorithm: ClassifierAlgorithm,
    predictors: Iterable[str],
    model_id: str,
) -> FittedClassifier:
    """Fit a configured classifier on verified, complete labeled training windows."""
    predictors = tuple(predictors)
    x, labels, weights, complete = _fit_inputs(population, predictors, model_id)
    prior = _prior(labels[complete], weights[complete])
    if min(prior.values()) <= 0:
        raise ValueError(
            "All four mechanisms need positive classifier training support"
        )
    predictor = algorithm.fit(
        x[complete], labels[complete], sample_weight=weights[complete]
    )
    return FittedClassifier(
        population.experiment,
        population.population_id,
        model_id,
        predictors,
        algorithm,
        predictor,
        prior,
        _admitted(population, complete, weights[complete]),
        feature_columns=population.feature_columns,
    )
