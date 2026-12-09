"""Fixed-epoch MLP training and explicit development checkpoint selection."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, cast

import numpy as np

from hedging.domain import MECHANISMS

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

__all__ = ["MLPClassifier", "FittedMLP", "MLPCheckpoint"]


@dataclass(frozen=True)
class MLPCheckpoint:
    """One explicit N/B-AUC checkpoint; ties retain the earlier selected epoch."""

    epoch: int
    training_loss: float
    model_tune_nb_auc: float
    best_epoch: int
    best_model_tune_nb_auc: float
    estimator_n_iter: int
    samples_seen: int


@dataclass(frozen=True)
class FittedMLP:
    """Fitted training transform, selected network and in-memory diagnostics."""

    model: "Pipeline"
    best_epoch: int
    best_model_tune_nb_auc: float | None = None
    history: tuple[MLPCheckpoint, ...] = ()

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
class MLPClassifier:
    """Train a ReLU/Adam network for a caller-specified epoch budget.

    fit uses only the supplied training arrays and returns the last epoch.
    fit_with_checkpoints additionally requires explicit tuning arrays, selects
    the largest N/B AUC of pB/(pB+pN), and retains the earliest tied checkpoint.
    Tuning observations never fit the scaler or network. Role admission and
    family separation remain the caller's responsibility for that array method.
    No internal validation split or convergence claim is made.

    Positive weights are normalized to mean one and enter scaling and sklearn's
    minibatch loss. Zero-weight rows are excluded; equal weights use the original
    unweighted numerical path. The alpha penalty retains sklearn's minibatch
    normalization. Checkpoint callbacks receive isolated snapshots and own any
    persistence; this module performs no file I/O.
    """

    hidden_layer_sizes: tuple[int, ...]
    alpha: float
    learning_rate_init: float
    batch_size: int
    max_epochs: int
    random_state: int
    checkpoint_every: int = 10

    def __post_init__(self):
        hidden = tuple(self.hidden_layer_sizes)
        if not hidden or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value < 1
            for value in hidden
        ):
            raise ValueError("hidden_layer_sizes must contain positive integers")
        object.__setattr__(self, "hidden_layer_sizes", hidden)
        for name, minimum in (
            ("batch_size", 1),
            ("max_epochs", 1),
            ("checkpoint_every", 1),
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
        for name in ("alpha", "learning_rate_init"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(cast(float, value))
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate_init == 0:
            raise ValueError("learning_rate_init must be positive")

    def fit(self, x, y, *, sample_weight) -> FittedMLP:
        """Fit only training arrays, satisfying ClassifierAlgorithm."""
        return self._fit(x, y, sample_weight=sample_weight)

    def fit_with_checkpoints(
        self,
        x,
        y,
        *,
        sample_weight,
        tune_x,
        tune_y,
        checkpoint: Callable[[MLPCheckpoint, FittedMLP, bool], None] | None = None,
    ) -> FittedMLP:
        """Select using explicit tuning data; callbacks observe each best snapshot.

        Checkpoints occur every checkpoint_every epochs and at the final epoch.
        The score uses tuning B/N rows with equal weight, as in the original
        candidate. O/V rows are allowed but do not enter this selection metric.
        """
        values, labels = np.asarray(tune_x, dtype=float), np.asarray(tune_y)
        if (
            values.ndim != 2
            or labels.shape != (len(values),)
            or not np.isfinite(values).all()
            or not np.isin(labels, MECHANISMS).all()
            or not {"B", "N"}.issubset(labels.tolist())
        ):
            raise ValueError(
                "Tuning requires finite aligned named labels including both B and N"
            )
        if checkpoint is not None and not callable(checkpoint):
            raise ValueError("checkpoint must be callable")
        return self._fit(
            x,
            y,
            sample_weight=sample_weight,
            tune_x=values,
            tune_y=labels,
            checkpoint=checkpoint,
        )

    def _fit(self, x, y, *, sample_weight, tune_x=None, tune_y=None, checkpoint=None):
        from sklearn.metrics import roc_auc_score
        from sklearn.neural_network import MLPClassifier as SklearnMLP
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
        if tune_x is not None and tune_x.shape[1] != values.shape[1]:
            raise ValueError("Training and tuning feature widths must agree")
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
        scaled = scaler.transform(values)
        if tune_x is not None:
            if tune_y is None:
                raise ValueError("Tuning features require aligned labels")
            eligible = np.isin(tune_y, ("N", "B"))
            scaled_tune = scaler.transform(tune_x[eligible])
            is_break = tune_y[eligible] == "B"
        classifier = SklearnMLP(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            batch_size=self.batch_size,
            early_stopping=False,
            shuffle=True,
            random_state=self.random_state,
            max_iter=1,
        )
        classes = np.array(sorted(MECHANISMS))
        history = []
        best_classifier, best_auc, best_epoch = None, -np.inf, 0
        for epoch in range(1, self.max_epochs + 1):
            arguments = {"classes": classes if epoch == 1 else None}
            if weighted:
                arguments["sample_weight"] = weights
            classifier.partial_fit(scaled, labels, **arguments)
            if tune_x is None or (
                epoch % self.checkpoint_every != 0 and epoch != self.max_epochs
            ):
                continue
            probabilities = dict(
                zip(
                    classifier.classes_,
                    classifier.predict_proba(scaled_tune).T,
                    strict=True,
                )
            )
            denominator = probabilities["B"] + probabilities["N"]
            if not np.isfinite(denominator).all() or (denominator <= 0).any():
                raise FloatingPointError("Undefined N/B probability ratio")
            score = float(roc_auc_score(is_break, probabilities["B"] / denominator))
            improved = score > best_auc
            if improved:
                best_classifier, best_auc, best_epoch = (
                    deepcopy(classifier),
                    score,
                    epoch,
                )
            record = MLPCheckpoint(
                epoch=epoch,
                training_loss=float(classifier.loss_),
                model_tune_nb_auc=score,
                best_epoch=best_epoch,
                best_model_tune_nb_auc=best_auc,
                estimator_n_iter=int(classifier.n_iter_),
                samples_seen=int(classifier.t_),
            )
            history.append(record)
            if checkpoint is not None:
                snapshot = FittedMLP(
                    Pipeline([("scaler", scaler), ("classifier", best_classifier)]),
                    best_epoch,
                    best_auc,
                    tuple(history),
                )
                checkpoint(record, deepcopy(snapshot), improved)
        if tune_x is None:
            return FittedMLP(
                Pipeline([("scaler", scaler), ("classifier", classifier)]),
                self.max_epochs,
            )
        return FittedMLP(
            Pipeline([("scaler", scaler), ("classifier", best_classifier)]),
            best_epoch,
            best_auc,
            tuple(history),
        )
