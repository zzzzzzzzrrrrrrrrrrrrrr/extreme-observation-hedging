"""Histogram gradient-boosted trees for nonlinear mechanism classification."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np

from .._fitting import _unit_weights

if TYPE_CHECKING:
    from sklearn.ensemble import HistGradientBoostingClassifier

__all__ = ["GradientBoostingClassifier"]


def _positive_int(value, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"Supply an integer {name} >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class _GradientBoostingFit:
    model: "HistGradientBoostingClassifier"

    def predict(self, x):
        probs = np.maximum(self.model.predict_proba(x), np.finfo(np.float64).tiny)
        probs = probs / probs.sum(axis=1, keepdims=True)
        return dict(zip(self.model.classes_, probs.T, strict=True))


@dataclass(frozen=True)
class GradientBoostingClassifier:
    """Configure deterministic boosted trees without ungrouped internal splits."""

    max_iter: int = 100
    learning_rate: float = 0.05
    max_leaf_nodes: int | None = 15
    max_depth: int | None = None
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    random_state: int = 0

    def __post_init__(self):
        _positive_int(self.max_iter, "max_iter", minimum=1)
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, Real)
            or not np.isfinite(self.learning_rate)
            or not (0.0 < self.learning_rate <= 1.0)
        ):
            raise ValueError("Supply a finite learning_rate in (0, 1]")
        if self.max_leaf_nodes is not None:
            _positive_int(self.max_leaf_nodes, "max_leaf_nodes", minimum=2)
        if self.max_depth is not None:
            _positive_int(self.max_depth, "max_depth", minimum=1)
        _positive_int(self.min_samples_leaf, "min_samples_leaf", minimum=1)
        if (
            isinstance(self.l2_regularization, bool)
            or not isinstance(self.l2_regularization, Real)
            or not np.isfinite(self.l2_regularization)
            or self.l2_regularization < 0.0
        ):
            raise ValueError("Supply finite nonnegative l2_regularization")
        if isinstance(self.random_state, bool) or not isinstance(
            self.random_state, Integral
        ):
            raise ValueError("Supply an integer random_state for reproducible fits")

    def fit(self, x, y, *, sample_weight):
        from sklearn.ensemble import HistGradientBoostingClassifier

        positive = sample_weight > 0
        unit = _unit_weights(sample_weight[positive])
        # Preserve effective sample-count scaling while keeping predictions
        # invariant to multiplying all weights by a positive scalar.
        effective_weights = unit * len(unit)
        estimator = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=float(self.learning_rate),
            max_iter=int(self.max_iter),
            max_leaf_nodes=(
                None if self.max_leaf_nodes is None else int(self.max_leaf_nodes)
            ),
            max_depth=None if self.max_depth is None else int(self.max_depth),
            min_samples_leaf=int(self.min_samples_leaf),
            l2_regularization=float(self.l2_regularization),
            early_stopping=False,
            random_state=int(self.random_state),
        )
        estimator.fit(x[positive], y[positive], sample_weight=effective_weights)
        return _GradientBoostingFit(estimator)
