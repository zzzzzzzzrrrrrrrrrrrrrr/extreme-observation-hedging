"""Gaussian class densities fitted to unscaled observable predictors."""

from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

from .._fitting import _unit_weights

if TYPE_CHECKING:
    from sklearn.naive_bayes import GaussianNB

__all__ = ["GaussianNaiveBayes"]


@dataclass(frozen=True)
class _GaussianFit:
    model: "GaussianNB"

    def predict(self, x):
        return dict(
            zip(self.model.classes_, self.model.predict_proba(x).T, strict=True)
        )


@dataclass(frozen=True)
class GaussianNaiveBayes:
    """Configure variance smoothing without imposing another algorithm's scaler."""

    var_smoothing: float

    def __post_init__(self):
        if (
            isinstance(self.var_smoothing, bool)
            or not isinstance(self.var_smoothing, Real)
            or not np.isfinite(self.var_smoothing)
            or self.var_smoothing <= 0
        ):
            raise ValueError("Supply positive finite Gaussian variance smoothing")

    def fit(self, x, y, *, sample_weight):
        from sklearn.naive_bayes import GaussianNB

        positive = sample_weight > 0
        model = GaussianNB(var_smoothing=self.var_smoothing).fit(
            x[positive],
            y[positive],
            sample_weight=_unit_weights(sample_weight[positive]),
        )
        return _GaussianFit(model)
