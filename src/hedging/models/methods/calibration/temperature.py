"""Temperature calibration on independently held-out simulation families."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.features import validate_feature_columns
from hedging.models.api import Experiment, Probabilities
from hedging.models.api.probabilities import (
    NamedPrior,
    normalize_log_scores,
    probability_vector,
)

if TYPE_CHECKING:
    from hedging.models.training import TrainingPopulation

__all__ = ["TemperatureCalibration", "fit_temperature"]


@dataclass(frozen=True)
class TemperatureCalibration:
    experiment: Experiment
    model_id: str
    calibrator_id: str
    training_population_id: str
    calibration_population_id: str
    training_prior: Mapping[str, float]
    base_prior: Mapping[str, float]
    calibration_effective_prior: Mapping[str, float]
    admitted: pd.DataFrame
    temperature: float
    bounds: tuple[float, float]
    alignment: str
    feature_columns: tuple[str, ...] = field(kw_only=True)

    def __post_init__(self):
        object.__setattr__(
            self, "feature_columns", validate_feature_columns(self.feature_columns)
        )
        for name in ("training_prior", "base_prior", "calibration_effective_prior"):
            prior = dict(getattr(self, name))
            if (probability_vector(prior) <= 0).any():
                raise ValueError(
                    "An accepted calibration needs positive support in every class"
                )
            object.__setattr__(self, name, NamedPrior(prior))
        if not np.allclose(
            probability_vector(self.training_prior),
            probability_vector(self.calibration_effective_prior),
            rtol=1e-9,
            atol=0,
        ):
            raise ValueError("Training and calibration effective priors differ")

    def apply(self, raw: Probabilities) -> Probabilities:
        raw.verify()
        if raw.signals.feature_columns != self.feature_columns:
            raise ValueError("Calibration requires its fitted feature schema")
        if (
            raw.stage != "raw"
            or raw.model_id != self.model_id
            or raw.experiment != self.experiment
            or raw.training_population_id != self.training_population_id
            or not np.allclose(
                probability_vector(raw.training_prior),
                probability_vector(self.training_prior),
                rtol=1e-9,
                atol=0,
            )
        ):
            raise ValueError(
                "Calibration requires the same raw classifier, training population and experiment"
            )
        rows = raw.rows.copy()
        ok = rows.status.eq("available")
        with np.errstate(divide="ignore"):
            logs = np.log(rows.loc[ok, list(MECHANISMS)].to_numpy(dtype=float))
        if ok.any():
            rows.loc[ok, list(MECHANISMS)] = normalize_log_scores(
                logs, self.temperature
            )
        return replace(
            raw,
            rows=rows,
            stage="calibrated",
            calibrator_id=self.calibrator_id,
            calibration_population_id=self.calibration_population_id,
            calibration_effective_prior=self.calibration_effective_prior,
        )


def fit_temperature(
    population: "TrainingPopulation",
    raw_batches: Iterable[Probabilities],
    *,
    training: "TrainingPopulation",
    training_rows: pd.DataFrame,
    training_loss_weights: pd.Series | None = None,
    plan,
    calibrator_id: str,
    temperature_bounds: Iterable[float],
    alignment: str,
) -> TemperatureCalibration:
    """Fit score-conditional NLL with explicit bounds and verified V2 source prior.

    Choose 'class_reweight' or 'verify' for a calibration sample already aligned.
    The caller first predicts each observable input from population.signals().
    """
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp

    if (
        population.role != "probability_calibration"
        or not population.targets.split.eq(population.role).all()
    ):
        raise ValueError(
            "Fit temperature only on the designated probability_calibration role"
        )
    population.verify()
    if not isinstance(calibrator_id, str) or not calibrator_id.strip():
        raise ValueError("Supply a versioned calibrator identity")
    if alignment not in ("class_reweight", "verify"):
        raise ValueError("Declare how to align the effective calibration prior")
    lo, hi = temperature_bounds
    if not np.isfinite([lo, hi]).all() or not 0 < lo < hi:
        raise ValueError("Temperature bounds must be positive, finite and ordered")
    raw_batches = tuple(raw_batches)
    if not raw_batches:
        raise ValueError("No raw calibration predictions")
    for batch in raw_batches:
        batch.verify()
    first = raw_batches[0]
    if first.training_population_id == population.population_id:
        raise ValueError("Training and calibration populations must be independent")
    train = probability_vector(first.training_prior)
    if (train <= 0).any():
        raise ValueError("All four classes need training support")
    frames = []
    sources = {
        (s.source_id, s.calendar.clock_id): s.identity for s in population.signals()
    }
    for batch in raw_batches:
        identity = (batch.signals.source_id, batch.signals.calendar.clock_id)
        if (
            batch.stage != "raw"
            or batch.experiment != population.experiment
            or batch.model_id != first.model_id
            or batch.training_population_id != first.training_population_id
            or not np.allclose(
                probability_vector(batch.training_prior), train, rtol=1e-9, atol=0
            )
            or batch.signals.identity != sources.get(identity)
        ):
            raise ValueError(
                "Incompatible raw calibration predictions or source provenance"
            )
        frames.append(
            batch.rows.rename(columns={"signal_session": "session"}).assign(
                generation_id=identity[0], clock_id=identity[1]
            )
        )
    keys = ["generation_id", "clock_id", "series_id", "session"]
    expected = pd.MultiIndex.from_frame(population.audit[keys])
    scores = pd.concat(frames, ignore_index=True).set_index(keys)
    if (
        not scores.index.is_unique
        or len(scores) != len(expected)
        or not expected.isin(scores.index).all()
    ):
        raise ValueError("Missing, duplicate or extra calibration prediction keys")
    scores = scores.reindex(expected).reset_index(drop=True)
    signal_keys = ["series_id", "session"]
    consumed = pd.concat(
        [b.signals.rows for b in raw_batches], ignore_index=True
    ).set_index(signal_keys)
    reference = population.features.set_index(signal_keys)
    if not consumed.reindex(index=reference.index, columns=reference.columns).equals(
        reference
    ):
        raise ValueError(
            "Calibration scores were made from different observable features"
        )
    eligible = (
        scores.status.eq("available")
        & population.targets.class_available
        & population.weights.gt(0)
    )
    admitted = (
        population.audit.loc[eligible]
        .assign(
            mechanism=population.targets.loc[eligible, "mechanism"],
            base_weight=population.weights[eligible],
        )
        .copy()
    )
    y = pd.Index(MECHANISMS).get_indexer(admitted.mechanism)
    if (y < 0).any():
        raise ValueError("Unknown calibration class")
    base = admitted.base_weight.to_numpy()
    if not np.isfinite(base).all() or set(y) != set(range(len(MECHANISMS))):
        raise ValueError("All four classes need finite positive calibration support")
    log_base = np.log(base)
    log_mass = np.array([logsumexp(log_base[y == k]) for k in range(len(MECHANISMS))])
    base_prior = np.exp(log_mass - logsumexp(log_mass))
    if (base_prior <= 0).any():
        raise ValueError("Base calibration class mass is not representable")
    if alignment == "class_reweight":
        weights = np.exp(log_base - log_mass[y]) * train[y]
    else:
        weights = np.exp(log_base - logsumexp(log_mass))
    effective = np.bincount(y, weights=weights, minlength=4) / weights.sum()
    if (effective <= 0).any() or not np.allclose(train, effective, rtol=1e-9, atol=0):
        raise ValueError("Training and calibration effective priors differ")
    admitted["effective_weight"] = weights
    training.verify_first_stage_admission(
        population,
        plan=plan,
        training_rows=training_rows,
        calibration_rows=admitted,
        probabilities=first,
        training_loss_weights=training_loss_weights,
    )
    probs = scores.loc[eligible, list(MECHANISMS)].to_numpy(dtype=float)
    with np.errstate(divide="ignore"):
        logs = np.log(probs)
    observed = logs[np.arange(len(y)), y]
    if not np.isfinite(observed).all():
        raise ValueError("Observed calibration class has zero raw probability")
    centered = logs - logs.max(axis=1, keepdims=True)
    truth = centered[np.arange(len(y)), y]

    def loss(temperature):
        losses = logsumexp(centered / temperature, axis=1) - truth / temperature
        return np.average(losses, weights=weights)

    optimum = minimize_scalar(loss, bounds=(lo, hi), method="bounded")
    if not optimum.success:
        raise ValueError("Temperature optimization failed")
    candidates = [np.clip(1.0, lo, hi), lo, hi, optimum.x]
    temperature = float(min(candidates, key=loss))
    return TemperatureCalibration(
        population.experiment,
        first.model_id,
        calibrator_id,
        first.training_population_id,
        population.population_id,
        dict(first.training_prior),
        dict(zip(MECHANISMS, base_prior, strict=True)),
        dict(zip(MECHANISMS, effective, strict=True)),
        admitted,
        temperature,
        (lo, hi),
        alignment,
        feature_columns=population.feature_columns,
    )
