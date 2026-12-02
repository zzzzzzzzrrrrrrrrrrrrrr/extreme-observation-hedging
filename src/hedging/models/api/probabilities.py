"""Named probability deliveries and their supporting mass arithmetic."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from hedging.domain import MECHANISMS
from .inputs import Experiment, Signals, _name, _numbers, check_prediction_spec
from ._validation import _KEYS, _aligned, _prediction_digest, _verify_prediction

__all__ = ["Probabilities", "NamedPrior", "probability_vector", "normalize_log_scores"]


def normalize_log_scores(log_scores, scale=1.0):
    """Normalize rows to probability masses, preserving exact zeros in log space."""
    centered = (log_scores - log_scores.max(axis=1, keepdims=True)) / scale
    probabilities = np.exp(centered)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def probability_vector(mapping: Mapping[str, float]) -> NDArray[np.float64]:
    """Return named N/O/V/B masses in canonical order; zero mass is meaningful."""
    if not isinstance(mapping, Mapping) or set(mapping) != set(MECHANISMS):
        raise ValueError("Supply a named probability for each N/O/V/B mechanism")
    values = [mapping[s] for s in MECHANISMS]
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in values):
        raise ValueError("Probabilities must be numeric masses")
    p = np.asarray(values, dtype=float)
    if (
        not np.isfinite(p).all()
        or (p < 0).any()
        or not np.isclose(p.sum(), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Probabilities must be finite, nonnegative and sum to one")
    return p


@dataclass(frozen=True, eq=False)
class NamedPrior(Mapping):
    """A fit's immutable, serializable copy of four mechanism masses."""

    values_by_state: tuple

    def __init__(self, mapping):
        object.__setattr__(self, "values_by_state", tuple(probability_vector(mapping)))

    def __getitem__(self, key):
        try:
            return self.values_by_state[MECHANISMS.index(key)]
        except ValueError:
            raise KeyError(key) from None

    def __iter__(self):
        return iter(MECHANISMS)

    def __len__(self):
        return len(MECHANISMS)


@dataclass(frozen=True)
class Probabilities:
    signals: Signals
    experiment: Experiment
    model_id: str
    rows: pd.DataFrame
    training_prior: Mapping
    training_population_id: str = field(kw_only=True)
    stage: str = "raw"
    calibrator_id: str | None = None
    calibration_effective_prior: Mapping | None = None
    calibration_population_id: str | None = None
    target_prior: Mapping | None = None
    target_prior_id: str | None = None
    prior_rule_id: str | None = None

    def __post_init__(self):
        check_prediction_spec(self.experiment, self.signals)
        _name(self.model_id)
        _name(self.training_population_id)
        probability_vector(self.training_prior)
        if self.stage not in ("raw", "calibrated", "target_adjusted"):
            raise ValueError("Unknown probability stage")
        for active, values in (
            (self.stage != "raw", (self.calibrator_id, self.calibration_population_id)),
            (
                self.stage == "target_adjusted",
                (self.target_prior_id, self.prior_rule_id),
            ),
        ):
            for value in values:
                if active:
                    _name(value)
                elif value is not None:
                    raise ValueError("Metadata belongs to another probability stage")
        for active, prior in (
            (self.stage != "raw", self.calibration_effective_prior),
            (self.stage == "target_adjusted", self.target_prior),
        ):
            if active:
                if prior is None:
                    raise ValueError(
                        "Supply a named probability for each N/O/V/B mechanism"
                    )
                probability_vector(prior)
            elif prior is not None:
                raise ValueError("Prior belongs to another probability stage")
        expected = self.signals.rows.rename(columns={"session": "signal_session"})
        rows = _aligned(self.rows, expected, _KEYS, [*_KEYS, "status", *MECHANISMS])
        masses = _numbers(rows, MECHANISMS)
        ok = rows.status.eq("available").to_numpy()
        if (
            not np.isfinite(masses[ok]).all()
            or (masses[ok] < 0).any()
            or not np.allclose(masses[ok].sum(axis=1), 1, rtol=0, atol=1e-10)
            or not np.isnan(masses[~ok]).all()
        ):
            raise ValueError("Status and named probability masses disagree")
        if self.stage != "raw":
            assert self.calibration_effective_prior is not None
            source = probability_vector(self.calibration_effective_prior)
            if self.stage == "target_adjusted":
                assert self.target_prior is not None
                target = probability_vector(self.target_prior)
                if ((source == 0) & (target > 0)).any():
                    raise ValueError(
                        "Target mass outside the calibration source support"
                    )
                support = target
            else:
                support = source
            if (masses[ok][:, support == 0] != 0).any():
                raise ValueError(
                    "Published probability outside the declared population support"
                )
        for key in ("training_prior", "calibration_effective_prior", "target_prior"):
            value = getattr(self, key)
            if value is not None:
                object.__setattr__(self, key, NamedPrior(value))
        object.__setattr__(self, "rows", rows)
        self._content_id: str
        object.__setattr__(self, "_content_id", _prediction_digest(self))

    @property
    def content_id(self) -> str:
        return self._content_id

    def verify(self) -> None:
        _verify_prediction(self)
