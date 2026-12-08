"""Random-forest state probabilities with explicit effective training weights."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, cast

import numpy as np

from hedging.domain import MECHANISMS

if TYPE_CHECKING:
    from sklearn.ensemble import RandomForestClassifier as SklearnRandomForest

__all__ = ["RandomForestClassifier"]


@dataclass(frozen=True)
class _RandomForestFit:
    model: "SklearnRandomForest"

    def predict(self, x):
        values = np.asarray(x, dtype=float)
        if (
            values.ndim != 2
            or values.shape[1] != self.model.n_features_in_
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Prediction requires the fitted width and finite observables"
            )
        if not len(values):
            return {state: np.empty(0, dtype=float) for state in MECHANISMS}
        return dict(
            zip(self.model.classes_, self.model.predict_proba(values).T, strict=True)
        )


@dataclass(frozen=True, kw_only=True)
class RandomForestClassifier:
    """Fit a Gini forest without scaling, class balancing or out-of-bag selection.

    Zero-weight rows are excluded. Positive weights are normalized to mean one
    and passed directly to sklearn; equal weights use its unweighted path.
    Bootstrap behavior is sklearn's configured forest behavior, with no separate
    training-population resampling. Caller settings, including seed and worker
    count, can reproduce the original candidate's numerical configuration.
    """

    n_estimators: int
    min_samples_leaf: int
    max_features: str | int | float | None
    random_state: int
    n_jobs: int = 1
    max_depth: int | None = None
    bootstrap: bool = True

    def __post_init__(self):
        for name, minimum in (
            ("n_estimators", 1),
            ("min_samples_leaf", 1),
            ("random_state", 0),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.random_state > 2**32 - 1:
            raise ValueError("random_state must fit an unsigned 32-bit seed")
        if (
            isinstance(self.n_jobs, bool)
            or not isinstance(self.n_jobs, Integral)
            or self.n_jobs == 0
        ):
            raise ValueError("n_jobs must be a nonzero integer")
        if self.max_depth is not None and (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, Integral)
            or self.max_depth < 1
        ):
            raise ValueError("max_depth must be None or a positive integer")
        value = self.max_features
        if value is not None and not (
            isinstance(value, str)
            and value in ("sqrt", "log2")
            or not isinstance(value, bool)
            and isinstance(value, Integral)
            and cast(int, value) >= 1
            or not isinstance(value, (bool, Integral))
            and isinstance(value, Real)
            and np.isfinite(cast(float, value))
            and 0 < cast(float, value) <= 1
        ):
            raise ValueError(
                "max_features must be sqrt, log2, None, a positive count or fraction"
            )
        if not isinstance(self.bootstrap, bool):
            raise ValueError("bootstrap must be boolean")

    def fit(self, x, y, *, sample_weight):
        from sklearn.ensemble import RandomForestClassifier as SklearnRandomForest

        values, labels = np.asarray(x, dtype=float), np.asarray(y)
        weights = np.asarray(sample_weight, dtype=float)
        if (
            values.ndim != 2
            or values.shape[1] < 1
            or labels.shape != (len(values),)
            or weights.shape != (len(values),)
        ):
            raise ValueError("Require aligned feature rows, labels and weights")
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Training weights must be finite and nonnegative")
        positive = weights > 0
        values, labels, weights = values[positive], labels[positive], weights[positive]
        if not np.isfinite(values).all() or set(labels) != set(MECHANISMS):
            raise ValueError(
                "Require finite retained observables and all named N/O/V/B states"
            )
        model = SklearnRandomForest(
            n_estimators=self.n_estimators,
            criterion="gini",
            max_depth=self.max_depth,
            min_samples_split=2,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            class_weight=None,
            oob_score=False,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        if np.all(weights == weights[0]):
            model.fit(values, labels)
        else:
            weights = weights / weights.max()
            weights *= len(weights) / weights.sum()
            if not np.isfinite(weights).all() or (weights <= 0).any():
                raise FloatingPointError(
                    "Positive training weight lost during normalization"
                )
            model.fit(values, labels, sample_weight=weights)
        return _RandomForestFit(model)
