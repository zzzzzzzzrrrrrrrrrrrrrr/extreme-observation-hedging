"""Observable inference inputs and keyed, versioned M3 forecast records."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields
import hashlib
from numbers import Real
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.domain import TradingCalendar
from hedging.domain.artifacts import content_digest
from hedging.reference import FEATURE_COLUMNS

__all__ = [
    "Experiment",
    "Signals",
    "ReferenceInputs",
    "Probabilities",
    "ExpertLevels",
    "Forecasts",
    "observable_matrix",
    "probability_vector",
    "check_prediction_spec",
    "forecast_grid",
    "ClassifierAlgorithm",
    "ClassifierPredictor",
    "RegressorAlgorithm",
    "RegressorPredictor",
]

_KEYS = ["series_id", "signal_session"]
_HKEYS = [*_KEYS, "horizon"]


class ClassifierPredictor(Protocol):
    def predict(self, x: NDArray[np.float64]) -> Mapping[str, NDArray[np.float64]]: ...


class ClassifierAlgorithm(Protocol):
    def fit(
        self,
        x: NDArray[np.float64],
        y: NDArray,
        *,
        sample_weight: NDArray[np.float64],
    ) -> ClassifierPredictor: ...


class RegressorPredictor(Protocol):
    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]: ...


class RegressorAlgorithm(Protocol):
    def fit(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        *,
        sample_weight: NDArray[np.float64],
    ) -> RegressorPredictor: ...


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supply nonempty versioned identities")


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


def _feature_schema(feature_columns):
    """Validate declared observables without importing simulation or supervision."""
    if isinstance(feature_columns, (str, set, frozenset, Mapping)):
        raise ValueError("Declare an ordered observable feature schema")
    names = tuple(feature_columns)
    reserved = {
        "series_id",
        "session",
        "signal_session",
        "true_beta",
        "mechanism",
        "family_id",
        "seed",
        "base_beta",
        "base_residual_scale",
        "market_sd",
        "calibration_id",
        "calibration_source_id",
        "source_series_id",
        "source_session",
        "generation_id",
        "dgp_id",
        "dgp_version",
        "innovation_group_id",
        "experiment_id",
        "plan_id",
        "clock_id",
        "source_id",
        "artifact_id",
        "feature_spec_id",
        "first_session",
        "first_signal_session",
        "last_session",
        "class_available",
        "reference_available",
        "split",
        "shock_start",
        "additive_shock",
        "residual_multiplier",
        "beta_jump",
        "is_warmup",
    }
    if (
        not names
        or not all(isinstance(name, str) and name.strip() for name in names)
        or len(names) != len(set(names))
        or reserved.intersection(names)
        or any(
            name.startswith(("future_beta_", "target_", "beta_available_"))
            for name in names
        )
    ):
        raise ValueError(
            "Declare distinct observable feature names, excluding truth and metadata"
        )
    return names


def observable_matrix(
    frame: pd.DataFrame,
    predictors: Iterable[str],
    *,
    feature_columns: Iterable[str] = FEATURE_COLUMNS,
) -> NDArray[np.float64]:
    """Project declared observables. Keys, index, truth and lineage never enter X."""
    schema = _feature_schema(feature_columns)
    names = tuple(predictors)
    if not names or len(names) != len(set(names)) or not set(names) <= set(schema):
        raise ValueError(
            "Choose distinct predictors from the declared observable feature schema"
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
    feature_columns: tuple[str, ...] = field(default=FEATURE_COLUMNS, kw_only=True)

    def __post_init__(self):
        _name(self.source_id)
        _name(self.feature_spec_id)
        if self.transfer_id is not None:
            _name(self.transfer_id)
        schema = _feature_schema(self.feature_columns)
        object.__setattr__(self, "feature_columns", schema)
        frame = self.rows
        if (
            frame.empty
            or not frame.columns.is_unique
            or not {"series_id", "session", *schema} <= set(frame)
            or not set(frame) <= {"series_id", "session", *schema, "beta_before"}
        ):
            raise ValueError(
                "Signals require only keys and the full observable feature schema"
            )
        observable_matrix(frame, schema, feature_columns=schema)
        if "beta_before" in frame and "beta_before" not in schema:
            observable_matrix(frame, ["beta_before"], feature_columns=("beta_before",))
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
        self._source_metadata: dict[str, object]
        self._content_id: str
        object.__setattr__(self, "_source_metadata", dict(rows.attrs))
        object.__setattr__(self, "_content_id", self._digest())

    def _digest(self) -> str:
        columns = list(
            dict.fromkeys(
                [
                    *self.feature_columns,
                    *(["beta_before"] if "beta_before" in self.rows else []),
                ]
            )
        )
        canonical = self.rows[["series_id", "session", *columns]].sort_values(
            ["series_id", "session"]
        )
        hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy(
            dtype="<u8"
        )
        digest = hashlib.sha256(repr(self.feature_columns).encode())
        digest.update(hashes.tobytes())
        return digest.hexdigest()

    @property
    def content_id(self) -> str:
        return self._content_id

    def verify(self) -> None:
        if (
            not {"series_id", "session", *self.feature_columns} <= set(self.rows)
            or not set(self.rows)
            <= {"series_id", "session", *self.feature_columns, "beta_before"}
            or not self.rows.columns.is_unique
            or self.rows.attrs != self._source_metadata
            or self._digest() != self._content_id
        ):
            raise ValueError(
                "Observable signal delivery changed after binding its source"
            )

    @property
    def reference_beta(self) -> pd.Series:
        """Observable correction/revision anchor; not an implicit predictor."""
        if "beta_before" not in self.rows:
            raise ValueError(
                "This research operation requires an explicit reference beta anchor"
            )
        return self.rows["beta_before"]

    @property
    def identity(self):
        return (
            self.source_id,
            self.calendar.clock_id,
            self.feature_spec_id,
            self.feature_columns,
            self.rows.attrs.get("dgp_id"),
            self.rows.attrs.get("dgp_version"),
            self.transfer_id,
        )


def check_prediction_spec(
    experiment: Experiment,
    signals: Signals,
    *,
    feature_columns: Iterable[str] | None = None,
) -> None:
    signals.verify()
    if feature_columns is not None and signals.feature_columns != tuple(
        feature_columns
    ):
        raise ValueError("Prediction feature schema differs from fitted schema")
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


def forecast_grid(signals: "Signals | ReferenceInputs") -> pd.DataFrame:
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


def _prediction_digest(artifact) -> str:
    """Bind a validated delivery, including mutable rows and nested provenance."""
    signals = artifact.signals
    source = (
        signals.identity
        if isinstance(signals, Signals)
        else (
            signals.source_id,
            signals.calendar.clock_id,
            signals.reference_spec_id,
            signals.market_id,
        )
    )
    rows = artifact.rows
    parts = [type(artifact).__name__, source, signals._content_id]
    for item in fields(artifact):
        if item.name not in {"rows", "signals"}:
            parts.extend((item.name, getattr(artifact, item.name)))
    return content_digest(*parts, rows)


def _verify_prediction(artifact) -> None:
    artifact.signals.verify()
    try:
        intact = _prediction_digest(artifact) == artifact.content_id
    except (TypeError, ValueError, AttributeError):
        intact = False
    if not intact:
        raise ValueError("Prediction delivery changed after binding its content")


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
                object.__setattr__(self, key, _NamedPrior(value))
        object.__setattr__(self, "rows", rows)
        self._content_id: str
        object.__setattr__(self, "_content_id", _prediction_digest(self))

    @property
    def content_id(self) -> str:
        return self._content_id

    def verify(self) -> None:
        _verify_prediction(self)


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
        self._content_id: str
        object.__setattr__(self, "_content_id", _prediction_digest(self))

    @property
    def content_id(self) -> str:
        return self._content_id

    def verify(self) -> None:
        _verify_prediction(self)


@dataclass(frozen=True)
class ReferenceInputs:
    """Causal pre/post reference estimates on a versioned observation clock."""

    rows: pd.DataFrame
    calendar: TradingCalendar
    source_id: str
    reference_spec_id: str
    market_id: int | str | None = field(kw_only=True)

    def __post_init__(self):
        _name(self.source_id)
        _name(self.reference_spec_id)
        columns = ["series_id", "session", "beta_before", "beta_after"]
        if (
            self.rows.empty
            or not self.rows.columns.is_unique
            or set(self.rows) != set(columns)
        ):
            raise ValueError("Supply reference keys and pre/post estimates only")
        rows = self.rows[columns].reset_index(drop=True).copy()
        rows.attrs.clear()
        rows["session"] = rows.session.map(self.calendar.label)
        if (
            rows.series_id.isna().any()
            or rows.duplicated(columns[:2]).any()
            or not rows.session.isin(self.calendar.sessions).all()
        ):
            raise ValueError(
                "Reference estimates require unique keys on the forecast clock"
            )
        _numbers(rows, columns[2:])
        object.__setattr__(self, "rows", rows)
        self._content_id: bytes
        object.__setattr__(self, "_content_id", self._digest())

    def _digest(self) -> bytes:
        digest = hashlib.sha256(repr(tuple(self.rows.columns)).encode())
        digest.update(
            pd.util.hash_pandas_object(self.rows, index=True).to_numpy("<u8").tobytes()
        )
        return digest.digest()

    def verify(self) -> None:
        if self.rows.attrs or self._digest() != self._content_id:
            raise ValueError("Reference estimates changed after binding their source")


@dataclass(frozen=True)
class Forecasts:
    signals: Signals | ReferenceInputs
    experiment: Experiment | None
    method_id: str
    rows: pd.DataFrame
    provenance: Mapping

    def evaluation_rows(self) -> pd.DataFrame:
        """Preserve the observable source stamps when concatenating forecast deliveries."""
        self.verify()
        rows = self.rows.copy()
        if isinstance(self.signals, Signals):
            assert self.experiment is not None  # Enforced by __post_init__.
            rows["plan_id"] = self.experiment.plan_id
            rows["feature_spec_id"] = self.signals.feature_spec_id
            for field in ("dgp_id", "dgp_version"):
                if field in self.signals.rows.attrs:
                    rows[field] = self.signals.rows.attrs[field]
        else:
            rows["reference_spec_id"] = self.signals.reference_spec_id
        return rows

    def __post_init__(self):
        _name(self.method_id)
        if isinstance(self.signals, ReferenceInputs):
            self.signals.verify()
            if (
                self.experiment is not None
                or "training_population_id" in self.provenance
                or self.provenance.get("reference_spec_id")
                != self.signals.reference_spec_id
            ):
                raise ValueError(
                    "A historical reference requires its reference specification and observation source"
                )
            _name(self.provenance.get("forecast_rule"))
        else:
            if not isinstance(self.experiment, Experiment):
                raise ValueError("A fitted forecast requires its training experiment")
            check_prediction_spec(self.experiment, self.signals)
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
        object.__setattr__(self, "provenance", deepcopy(dict(self.provenance)))
        self._content_id: str
        object.__setattr__(self, "_content_id", _prediction_digest(self))

    @property
    def content_id(self) -> str:
        return self._content_id

    def verify(self) -> None:
        _verify_prediction(self)
