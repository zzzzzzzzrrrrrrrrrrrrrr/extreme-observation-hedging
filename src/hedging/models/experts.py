"""Horizon- and mechanism-specific beta corrections published as beta levels."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from hedging.domain import MECHANISMS
from ._fitting import _admitted, _fit_inputs, _horizon_labels, _prediction_grid, _ridge
from .contracts import Experiment, ExpertLevels, Signals, observable_matrix

if TYPE_CHECKING:
    from .training import TrainingPopulation

__all__ = ["fit_experts", "FittedExperts"]


@dataclass(frozen=True)
class FittedExperts:
    experiment: Experiment
    training_population_id: str
    model_id: str
    predictors: tuple[str, ...]
    regularization: float
    heads: dict
    admitted: dict
    feature_columns: tuple[str, ...] = field(kw_only=True)

    def predict(self, signals: Signals) -> ExpertLevels:
        """Add each fitted correction to the same signal's reference beta exactly once."""
        grid, x, positions = _prediction_grid(
            signals, self.predictors, self.experiment, self.feature_columns
        )
        anchor = observable_matrix(
            signals.rows, ("beta_before",), feature_columns=self.feature_columns
        )[positions, 0]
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


def fit_experts(
    population: "TrainingPopulation",
    *,
    predictors: Iterable[str],
    regularization: float,
    model_id: str,
) -> FittedExperts:
    """Fit eight independent standardized ridge heads to future beta minus beta_before."""
    predictors = tuple(predictors)
    x, labels, weights, complete = _fit_inputs(
        population, predictors, regularization, model_id
    )
    heads, admitted = {}, {}
    anchor = observable_matrix(
        population.features,
        ("beta_before",),
        feature_columns=population.feature_columns,
    )[:, 0]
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
        feature_columns=population.feature_columns,
    )
