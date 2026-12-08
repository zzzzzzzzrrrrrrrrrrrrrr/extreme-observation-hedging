"""Weighted Huber M-estimation with standardized predictors and an L2 slope penalty."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .._fitting import _fit_scaled, _regularization, _unit_weights

__all__ = ["HuberRegressor"]


@dataclass(frozen=True)
class _ConstantHuberFit:
    level: float
    n_features: int

    def predict(self, x):
        array = np.asarray(x, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_features:
            raise ValueError(
                f"Expected 2D predictor matrix with {self.n_features} columns"
            )
        return np.full(len(array), self.level, dtype=float)


@dataclass(frozen=True)
class HuberRegressor:
    """Configure outlier-robust Huber fits; each fit owns its scaler and slopes."""

    regularization: float
    epsilon: float = 1.35
    max_iter: int = 1000
    tol: float = 1e-7

    def __post_init__(self):
        _regularization(self.regularization)
        if (
            isinstance(self.epsilon, bool)
            or not isinstance(self.epsilon, Real)
            or not np.isfinite(self.epsilon)
            or self.epsilon <= 1.0
        ):
            raise ValueError("Supply finite Huber epsilon > 1.0")
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, Integral)
            or self.max_iter < 1
        ):
            raise ValueError("Supply an integer max_iter >= 1")
        if (
            isinstance(self.tol, bool)
            or not isinstance(self.tol, Real)
            or not np.isfinite(self.tol)
            or self.tol <= 0.0
        ):
            raise ValueError("Supply positive finite optimization tolerance")

    def fit(self, x, y, *, sample_weight):
        from sklearn.linear_model import HuberRegressor as SklearnHuberRegressor

        positive = sample_weight > 0
        _unit_weights(sample_weight[positive])
        y_pos = np.asarray(y[positive], dtype=float)
        if np.ptp(y_pos) == 0.0:
            # With zero target dispersion and positive L2 slope penalty, the
            # unique global optimum has zero slope and intercept y_pos[0],
            # avoiding singular sigma -> 0 division in joint scale estimation.
            return _ConstantHuberFit(float(y_pos[0]), int(x.shape[1]))

        estimator = SklearnHuberRegressor(
            epsilon=float(self.epsilon),
            alpha=float(self.regularization),
            max_iter=int(self.max_iter),
            tol=float(self.tol),
        )
        return _fit_scaled(estimator, x, y, sample_weight)
