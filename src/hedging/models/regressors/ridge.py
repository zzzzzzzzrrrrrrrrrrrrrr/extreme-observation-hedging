"""Weighted mean squared loss with standardized predictors and an L2 slope penalty."""

from dataclasses import dataclass

from .._fitting import _fit_scaled, _regularization

__all__ = ["RidgeRegressor"]


@dataclass(frozen=True)
class RidgeRegressor:
    """Configure independent ridge fits; each fit owns its scaler and coefficients."""

    regularization: float

    def __post_init__(self):
        _regularization(self.regularization)

    def fit(self, x, y, *, sample_weight):
        from sklearn.linear_model import Ridge

        return _fit_scaled(
            Ridge(alpha=self.regularization, solver="svd"), x, y, sample_weight
        )
