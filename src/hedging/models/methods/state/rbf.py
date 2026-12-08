"""Training-scaled Nyström RBF features with a multinomial logistic head."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, cast

import numpy as np

from hedging.domain import MECHANISMS

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

__all__ = ["RBFClassifier"]


@dataclass(frozen=True)
class _RBFFit:
    model: "Pipeline"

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
class RBFClassifier:
    """Own scaling, the RBF basis and the fitted logistic head.

    Positive weights are normalized to mean one; equal weights use the original
    unweighted sklearn path. Unequal weights enter both scaling and logistic
    loss. Nyström landmarks are sampled uniformly among positive-weight rows,
    without resampling the training population. C uses sklearn's sum-loss scale,
    so global weight scaling is immaterial but sample size still matters.
    Convergence warnings remain visible to the caller.
    """

    gamma: float
    C: float
    n_components: int
    random_state: int
    max_iter: int = 2000
    tol: float = 1e-6

    def __post_init__(self):
        for name in ("gamma", "C", "tol"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(cast(float, value))
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
        for name, minimum in (
            ("n_components", 1),
            ("max_iter", 1),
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

    def fit(self, x, y, *, sample_weight):
        from sklearn.kernel_approximation import Nystroem
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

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
        if self.n_components > len(values):
            raise ValueError(
                "Nyström components exceed the positive-weight training population"
            )
        weighted = not np.all(weights == weights[0])
        if weighted:
            weights = weights / weights.max()
            weights *= len(weights) / weights.sum()
            if not np.isfinite(weights).all() or (weights <= 0).any():
                raise FloatingPointError(
                    "Positive training weight lost during normalization"
                )
        scaler = StandardScaler()
        if weighted:
            scaler.fit(values, sample_weight=weights)
        else:
            scaler.fit(values)
        mapping = Nystroem(
            kernel="rbf",
            gamma=self.gamma,
            n_components=self.n_components,
            random_state=self.random_state,
            n_jobs=1,
        )
        mapped = mapping.fit_transform(scaler.transform(values))
        classifier = LogisticRegression(
            C=self.C,
            solver="lbfgs",
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
        )
        if weighted:
            classifier.fit(mapped, labels, sample_weight=weights)
        else:
            classifier.fit(mapped, labels)
        return _RBFFit(
            Pipeline(
                [("scaler", scaler), ("nystroem", mapping), ("classifier", classifier)]
            )
        )
