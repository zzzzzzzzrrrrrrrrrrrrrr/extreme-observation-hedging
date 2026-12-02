"""Direct beta-level fitting and delivery with horizon-specific target weights."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from hedging.domain import MECHANISMS
from .._fitting import (
    _admitted,
    _fit_inputs,
    _horizon_labels,
    _prediction_grid,
    _prior,
    _unit_weights,
)
from ..regressors.protocols import RegressorAlgorithm, RegressorPredictor
from hedging.models.api import (
    Experiment,
    Forecasts,
    Signals,
    probability_vector,
)

from hedging.models.api.probabilities import NamedPrior

if TYPE_CHECKING:
    from hedging.models.training import TrainingPopulation

__all__ = ["fit_direct", "FittedDirect"]


@dataclass(frozen=True)
class FittedDirect:
    experiment: Experiment
    training_population_id: str
    model_id: str
    predictors: tuple[str, ...]
    algorithms: Mapping[int, RegressorAlgorithm]
    _heads: Mapping[int, RegressorPredictor]
    base_priors: dict
    target_prior: Mapping[str, float]
    target_prior_id: str
    admitted: dict
    feature_columns: tuple[str, ...] = field(kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "target_prior", NamedPrior(self.target_prior))
        object.__setattr__(
            self,
            "base_priors",
            {h: NamedPrior(v) for h, v in self.base_priors.items()},
        )

    def predict(self, signals: Signals) -> Forecasts:
        """Publish unclipped levels on the same forecast grid as the state method."""
        grid, x, _ = _prediction_grid(
            signals, self.predictors, self.experiment, self.feature_columns
        )
        grid["beta_level"] = np.nan
        for horizon, head in self._heads.items():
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
    population: "TrainingPopulation",
    *,
    algorithm: RegressorAlgorithm | Mapping[int, RegressorAlgorithm],
    predictors: Iterable[str],
    model_id: str,
    target_prior: Mapping[str, float],
    target_prior_id: str,
) -> FittedDirect:
    """Fit direct levels with one configuration or explicit horizon choices."""
    algorithms: Mapping[int, RegressorAlgorithm] = (
        dict(algorithm)
        if isinstance(algorithm, Mapping)
        else dict.fromkeys((2, 3), algorithm)
    )
    if set(algorithms) != {2, 3}:
        raise ValueError("Specify a direct algorithm for each horizon")
    predictors = tuple(predictors)
    x, labels, weights, complete = _fit_inputs(population, predictors, model_id)
    if not isinstance(target_prior_id, str) or not target_prior_id.strip():
        raise ValueError("Supply the target prior ID")
    target: dict[str, float] = dict(
        zip(MECHANISMS, probability_vector(target_prior), strict=True)
    )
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
        heads[horizon] = algorithms[horizon].fit(
            x[ready], level[ready], sample_weight=effective
        )
        priors[horizon] = prior
        admitted[horizon] = _admitted(population, ready, effective, horizon)
    return FittedDirect(
        population.experiment,
        population.population_id,
        model_id,
        predictors,
        algorithms,
        heads,
        priors,
        target,
        target_prior_id,
        admitted,
        feature_columns=population.feature_columns,
    )
