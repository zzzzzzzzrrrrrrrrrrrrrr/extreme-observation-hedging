"""Weighted multinomial logistic loss with an L2 slope penalty."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._fitting import _fit_scaled, _regularization

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

__all__ = ["LogisticClassifier"]


@dataclass(frozen=True)
class _LogisticFit:
    model: "Pipeline"

    def predict(self, x):
        return dict(
            zip(self.model.classes_, self.model.predict_proba(x).T, strict=True)
        )


@dataclass(frozen=True)
class LogisticClassifier:
    """Configure a fit; standardization and learned coefficients belong to its result."""

    regularization: float

    def __post_init__(self):
        _regularization(self.regularization)

    def fit(self, x, y, *, sample_weight):
        from sklearn.linear_model import LogisticRegression

        estimator = LogisticRegression(
            C=1.0 / self.regularization, solver="lbfgs", tol=1e-10, max_iter=1000
        )
        return _LogisticFit(_fit_scaled(estimator, x, y, sample_weight))
