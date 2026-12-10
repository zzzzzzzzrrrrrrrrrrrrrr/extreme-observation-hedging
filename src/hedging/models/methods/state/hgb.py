"""Histogram gradient boosting with explicit weighting and named state outputs."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, cast

import numpy as np

from hedging.domain import MECHANISMS

if TYPE_CHECKING:
    from sklearn.ensemble import HistGradientBoostingClassifier

__all__ = ["HGBClassifier", "fit_intervention_hgb"]


@dataclass(frozen=True)
class _HGBFit:
    model: "HistGradientBoostingClassifier"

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
            return {state: np.empty(0, dtype=float) for state in self.model.classes_}
        return dict(
            zip(self.model.classes_, self.model.predict_proba(values).T, strict=True)
        )


@dataclass(frozen=True)
class _InterventionHGBFit:
    model: "HistGradientBoostingClassifier"

    def predict(self, x) -> np.ndarray:
        """Return P(additional target intervention), never named state probabilities."""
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
            return np.empty(0, dtype=float)
        positive = np.flatnonzero(self.model.classes_ == 1).item()
        return self.model.predict_proba(values)[:, positive]


@dataclass(frozen=True, kw_only=True)
class HGBClassifier:
    """Fit the existing classifier protocol without an internal validation split.

    Positive weights are normalized to mean one after excluding zero-weight
    rows. Thus global weight scaling does not change L2's effective scale.
    L2 is sklearn's penalty under that sum-loss scale, rather than the logistic
    baseline's unit-total-weight convention. Sample size still matters.

    Equal positive weights use the unweighted sklearn path, preserving the
    development experiments' binning and numerical fit. No standardization is
    applied. All four named states need positive-weight support. Configure
    research settings in the caller; this class declares no optimal defaults.
    """

    max_leaf_nodes: int
    max_iter: int
    learning_rate: float
    min_samples_leaf: int
    l2_regularization: float
    random_state: int
    early_stopping: bool = False

    def __post_init__(self):
        for name, minimum in (
            ("max_leaf_nodes", 2),
            ("max_iter", 1),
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
        for name in ("learning_rate", "l2_regularization"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(cast(float, value))
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0:
            raise ValueError("learning_rate must be positive")
        if self.early_stopping is not False:
            raise ValueError(
                "Use external grouped development selection; early_stopping must be False"
            )

    def fit(self, x, y, *, sample_weight):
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
        if not positive.any():
            raise ValueError("Require positive-weight training observations")
        values, labels, weights = values[positive], labels[positive], weights[positive]
        if not np.isfinite(values).all() or set(labels) != set(MECHANISMS):
            raise ValueError(
                "Require finite retained observables and all named N/O/V/B states"
            )
        return _HGBFit(_fit_hgb(values, labels, weights, self))


def _fit_hgb(values, labels, weights, settings):
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(
        max_leaf_nodes=settings.max_leaf_nodes,
        max_iter=settings.max_iter,
        learning_rate=settings.learning_rate,
        min_samples_leaf=settings.min_samples_leaf,
        l2_regularization=settings.l2_regularization,
        random_state=settings.random_state,
        early_stopping=False,
    )
    if np.all(weights == weights[0]):
        model.fit(values, labels)
    else:
        normalized = weights / weights.max()
        normalized *= len(weights) / normalized.sum()
        if not np.isfinite(normalized).all() or (normalized <= 0).any():
            raise FloatingPointError(
                "Positive training weight lost during normalization"
            )
        model.fit(values, labels, sample_weight=normalized)
    return model


def fit_intervention_hgb(
    x, y, *, sample_weight, settings: HGBClassifier
) -> _InterventionHGBFit:
    """Fit a binary controlled-intervention diagnostic with the same HGB settings.

    Integer labels 0/1 mean absence/presence of an *additional target-stock
    intervention*. They do not label historical latent N/O/V/B mechanisms.
    The fitted object's predict returns a one-dimensional probability for label
    1, not the named state probabilities accepted by the hedge combination.
    This entry shares HGB weighting and fitting arithmetic with HGBClassifier;
    the latter continues to require all four named states. The caller owns
    dated split integrity, matched populations and label construction.
    """
    if not isinstance(settings, HGBClassifier):
        raise TypeError("Supply explicit HGBClassifier settings")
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
    if not positive.any():
        raise ValueError("Require positive-weight training observations")
    values, labels, weights = values[positive], labels[positive], weights[positive]
    if (
        not np.isfinite(values).all()
        or labels.dtype.kind not in "iu"
        or set(labels) != {0, 1}
    ):
        raise ValueError("Require finite retained observables and integer labels 0/1")
    return _InterventionHGBFit(_fit_hgb(values, labels, weights, settings))
