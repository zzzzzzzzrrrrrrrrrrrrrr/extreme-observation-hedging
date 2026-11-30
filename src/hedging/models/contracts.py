"""Observable inference inputs and keyed, versioned M3 forecast records."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
from numbers import Real

import numpy as np
import pandas as pd

from hedging.mechanisms import MECHANISMS
from hedging.observations import TradingCalendar
from hedging.reference import FEATURE_COLUMNS

__all__ = [
    "Experiment",
    "Signals",
    "Probabilities",
    "ExpertLevels",
    "Forecasts",
    "observable_matrix",
    "probability_vector",
    "check_prediction_spec",
    "forecast_grid",
]

_KEYS = ["series_id", "signal_session"]
_HKEYS = [*_KEYS, "horizon"]


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supply nonempty versioned identities")


def probability_vector(mapping):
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
class _NamedPrior(Mapping):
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


def observable_matrix(frame, predictors):
    """Project named common observations. Keys, index, truth and lineage never enter X."""
    names = tuple(predictors)
    if (
        not names
        or len(names) != len(set(names))
        or not set(names) <= set(FEATURE_COLUMNS)
    ):
        raise ValueError(
            "Choose distinct predictors from the public observable feature schema"
        )
    if not frame.columns.is_unique or not set(names) <= set(frame):
        raise ValueError("Missing or repeated observable feature columns")
    for name in names:
        if not pd.api.types.is_numeric_dtype(
            frame[name]
        ) or pd.api.types.is_complex_dtype(frame[name]):
            raise ValueError(
                f"Observable {name} must be numeric or boolean, with explicit missing values"
            )
    values = frame.loc[:, list(names)].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("Infinite observable feature")
    return values


@dataclass(frozen=True)
class Experiment:
    """Common frozen fit protocol; inference observations have their own source."""

    experiment_id: str
    plan_id: str
    dgp_id: str
    dgp_version: str
    feature_spec_id: str
    weighting_id: str

    def __post_init__(self):
        for value in vars(self).values():
            _name(value)


@dataclass(frozen=True)
class Signals:
    """One source, forecast clock and observable feature version at signal closes."""

    rows: pd.DataFrame
    calendar: TradingCalendar
    source_id: str
    feature_spec_id: str
    transfer_id: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _name(self.source_id)
        _name(self.feature_spec_id)
        if self.transfer_id is not None:
            _name(self.transfer_id)
        frame = self.rows
        if (
            frame.empty
            or not frame.columns.is_unique
            or set(frame) != {"series_id", "session", *FEATURE_COLUMNS}
        ):
            raise ValueError(
                "Signals require only keys and the full observable feature schema"
            )
        observable_matrix(frame, FEATURE_COLUMNS)
        fields = {"generation_id", "dgp_id", "dgp_version"}
        present = fields.intersection(frame.attrs)
        if present and (
            present != fields or frame.attrs["generation_id"] != self.source_id
        ):
            raise ValueError("Conflicting or incomplete simulation source for signals")
        for key in present:
            _name(frame.attrs[key])
        for key, value in (
            ("source_id", self.source_id),
            ("feature_spec_id", self.feature_spec_id),
            ("clock_id", self.calendar.clock_id),
        ):
            if frame.attrs.get(key, value) != value:
                raise ValueError(f"Signals have an incompatible {key}")
        rows = frame.reset_index(drop=True).copy()
        allowed_attrs = fields | {"source_id", "feature_spec_id", "clock_id"}
        rows.attrs = {
            name: frame.attrs[name] for name in allowed_attrs.intersection(frame.attrs)
        }
        if rows.series_id.isna().any():
            raise ValueError("Every signal requires a series identity")
        labels = {v: self.calendar.label(v) for v in rows.session.unique()}
        rows["session"] = rows.session.map(labels)
        if (
            not rows.session.isin(self.calendar.sessions).all()
            or rows.duplicated(["series_id", "session"]).any()
        ):
            raise ValueError("Expected unique signals on the declared clock")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "_source_metadata", dict(rows.attrs))
        object.__setattr__(self, "_content_id", self._digest())

    def _digest(self):
        canonical = self.rows[["series_id", "session", *FEATURE_COLUMNS]].sort_values(
            ["series_id", "session"]
        )
        hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy(
            dtype="<u8"
        )
        return hashlib.sha256(hashes.tobytes()).hexdigest()

    @property
    def content_id(self):
        return self._content_id

    def verify(self):
        if (
            set(self.rows) != {"series_id", "session", *FEATURE_COLUMNS}
            or not self.rows.columns.is_unique
            or self.rows.attrs != self._source_metadata
            or self._digest() != self._content_id
        ):
            raise ValueError(
                "Observable signal delivery changed after binding its source"
            )

    @property
    def identity(self):
        return (
            self.source_id,
            self.calendar.clock_id,
            self.feature_spec_id,
            self.rows.attrs.get("dgp_id"),
            self.rows.attrs.get("dgp_version"),
            self.transfer_id,
        )


def check_prediction_spec(experiment, signals):
    signals.verify()
    if signals.feature_spec_id != experiment.feature_spec_id:
        raise ValueError(
            "Prediction feature specification differs from fitted experiment"
        )
    dgp = signals.rows.attrs.get("dgp_id")
    if (
        dgp is not None
        and (dgp, signals.rows.attrs["dgp_version"])
        != (experiment.dgp_id, experiment.dgp_version)
        and signals.transfer_id is None
    ):
        raise ValueError(
            "Cross-DGP inference requires a separately declared transfer protocol"
        )


def forecast_grid(signals):
    """Expected keys, including unavailable horizons beyond the schedule."""
    base = signals.rows[["series_id", "session"]].rename(
        columns={"session": "signal_session"}
    )
    clock = signals.calendar.sessions
    pos = clock.get_indexer(base.signal_session)
    labels = (
        pd.array(clock, dtype="Int64")
        if pd.api.types.is_integer_dtype(clock.dtype)
        else clock.array
    )
    frames = []
    for h in (2, 3):
        inside = pos + h < len(clock)
        target = labels.take(np.where(inside, pos + h, -1), allow_fill=True)
        frames.append(
            base.assign(
                horizon=h,
                target_session=target,
                status=np.where(inside, "available", "outside_clock"),
            )
        )
    return pd.concat(frames, ignore_index=True)


def _aligned(frame, expected, keys, columns):
    if not frame.columns.is_unique or set(frame) != set(columns):
        raise ValueError("Unexpected prediction columns")
    actual = frame.set_index(keys)
    wanted = expected.set_index(keys).index
    if (
        not actual.index.is_unique
        or len(actual) != len(wanted)
        or not wanted.isin(actual.index).all()
    ):
        raise ValueError("Duplicate, missing or unexpected prediction keys")
    rows = actual.reindex(wanted).reset_index()
    rows.attrs.clear()
    if not rows.status.map(lambda s: isinstance(s, str) and bool(s.strip())).all():
        raise ValueError("Every prediction requires an availability status")
    return rows


def _horizon_rows(signals, frame, payload):
    grid = forecast_grid(signals)
    rows = _aligned(frame, grid, _HKEYS, [*grid, *payload])
    got, expected = rows.target_session, grid.target_session
    has_target = expected.notna()
    if (
        not got.notna().equals(has_target)
        or not got[has_target].eq(expected[has_target]).all()
    ):
        raise ValueError("Forecast target disagrees with its horizon and trading clock")
    if not rows.status.eq("outside_clock").equals(~has_target):
        raise ValueError("Outside-clock horizons must retain their explicit status")
    return rows


def _numbers(rows, columns):
    numeric = rows[list(columns)].apply(pd.to_numeric, errors="raise")
    if any(pd.api.types.is_complex_dtype(t) for t in numeric.dtypes):
        raise ValueError("Complex forecasts are not real-valued predictions")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("Forecast values must be finite or explicitly missing")
    for i, column in enumerate(columns):
        rows[column] = values[:, i]
    return values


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
            source = probability_vector(self.calibration_effective_prior)
            if self.stage == "target_adjusted":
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
                object.__setattr__(self, key, _NamedPrior(value))
        object.__setattr__(self, "rows", rows)


@dataclass(frozen=True)
class ExpertLevels:
    signals: Signals
    experiment: Experiment
    model_id: str
    rows: pd.DataFrame
    training_population_id: str = field(kw_only=True)

    def __post_init__(self):
        check_prediction_spec(self.experiment, self.signals)
        _name(self.model_id)
        _name(self.training_population_id)
        rows = _horizon_rows(self.signals, self.rows, MECHANISMS)
        levels = _numbers(rows, MECHANISMS)
        if not np.isnan(levels[~rows.status.eq("available")]).all():
            raise ValueError("An unavailable expert record must have missing levels")
        object.__setattr__(self, "rows", rows)


@dataclass(frozen=True)
class Forecasts:
    signals: Signals
    experiment: Experiment
    method_id: str
    rows: pd.DataFrame
    provenance: Mapping

    def __post_init__(self):
        check_prediction_spec(self.experiment, self.signals)
        _name(self.method_id)
        _name(self.provenance.get("training_population_id"))
        identity = dict(
            source_id=self.signals.source_id,
            clock_id=self.signals.calendar.clock_id,
            method_id=self.method_id,
        )
        supplied = set(identity).intersection(self.rows)
        if supplied and (
            supplied != identity.keys()
            or any(
                not self.rows[key].eq(value).fillna(False).all()
                for key, value in identity.items()
            )
        ):
            raise ValueError(
                "Published forecast identity differs from its supplied source, clock or method"
            )
        rows = _horizon_rows(
            self.signals, self.rows.drop(columns=list(supplied)), ["beta_level"]
        )
        values = _numbers(rows, ["beta_level"])[:, 0]
        if not np.array_equal(np.isfinite(values), rows.status.eq("available")):
            raise ValueError(
                "An available forecast requires a finite, unclipped beta level"
            )
        rows = rows.assign(**identity)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "provenance", dict(self.provenance))
