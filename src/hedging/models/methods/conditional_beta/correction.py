"""Horizon- and mechanism-specific beta corrections published as beta levels."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from hedging.domain import MECHANISMS
from .._fitting import _admitted, _fit_inputs, _horizon_labels, _prediction_grid
from ..regressors.protocols import RegressorAlgorithm, RegressorPredictor
from hedging.models.api import (
    Experiment,
    ExpertLevels,
    Signals,
)

if TYPE_CHECKING:
    from hedging.models.training import TrainingPopulation

__all__ = ["fit_experts", "FittedExperts"]


@dataclass(frozen=True)
class FittedExperts:
    experiment: Experiment
    training_population_id: str
    model_id: str
    predictors: tuple[str, ...]
    algorithms: Mapping[tuple[int, str], RegressorAlgorithm]
    _heads: Mapping[tuple[int, str], RegressorPredictor | None]
    admitted: dict
    feature_columns: tuple[str, ...] = field(kw_only=True)

    def predict(self, signals: Signals) -> ExpertLevels:
        """Add each fitted correction to the same signal's reference beta exactly once."""
        grid, x, positions = _prediction_grid(
            signals, self.predictors, self.experiment, self.feature_columns
        )
        anchor = signals.reference_beta.to_numpy(dtype=float, na_value=np.nan)[
            positions
        ]
        grid.loc[grid.target_session.notna() & ~np.isfinite(anchor), "status"] = (
            "missing_reference"
        )
        grid[list(MECHANISMS)] = np.nan
        for (horizon, state), head in self._heads.items():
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


def fit_experts(
    population: "TrainingPopulation",
    *,
    algorithm: RegressorAlgorithm | Mapping[tuple[int, str], RegressorAlgorithm],
    predictors: Iterable[str],
    model_id: str,
) -> FittedExperts:
    """Fit independent corrections with one configuration or explicit state/horizon choices."""
    keys = {(horizon, state) for horizon in (2, 3) for state in MECHANISMS}
    algorithms = (
        dict(algorithm)
        if isinstance(algorithm, Mapping)
        else dict.fromkeys(keys, algorithm)
    )
    if set(algorithms) != keys:
        raise ValueError("Specify an expert algorithm for each state and horizon")
    predictors = tuple(predictors)
    x, labels, weights, complete = _fit_inputs(population, predictors, model_id)
    heads, admitted = {}, {}
    anchor = population.reference_beta.to_numpy(dtype=float, na_value=np.nan)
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
            admitted[key] = _admitted(
                population, mask, weights[mask], horizon, reference=anchor[mask]
            )
            heads[key] = (
                algorithms[key].fit(
                    x[mask], level[mask] - anchor[mask], sample_weight=weights[mask]
                )
                if (weights[mask] > 0).any()
                else None
            )
    return FittedExperts(
        population.experiment,
        population.population_id,
        model_id,
        predictors,
        algorithms,
        heads,
        admitted,
        feature_columns=population.feature_columns,
    )
