"""Observable inference inputs, fit identities and trading-session forecast grids."""

from collections.abc import Iterable
from dataclasses import dataclass, field
import hashlib

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from hedging.domain import TradingCalendar
from hedging.features import FEATURE_COLUMNS, validate_feature_columns

__all__ = [
    "Experiment",
    "Signals",
    "ReferenceInputs",
    "observable_matrix",
    "check_prediction_spec",
    "forecast_grid",
]


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supply nonempty versioned identities")


def _numbers(rows, columns):
    fields = rows[list(columns)]
    # Pandas converts temporal dtypes to integer ticks, including a finite NaT sentinel.
    if any(dtype.kind in "mM" for dtype in fields.dtypes):
        raise ValueError("Prediction values must be numeric, not dates or durations")
    numeric = fields.apply(pd.to_numeric, errors="raise")
    if any(pd.api.types.is_complex_dtype(t) for t in numeric.dtypes):
        raise ValueError("Complex forecasts are not real-valued predictions")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("Forecast values must be finite or explicitly missing")
    for i, column in enumerate(columns):
        rows[column] = values[:, i]
    return values


def observable_matrix(
    frame: pd.DataFrame,
    predictors: Iterable[str],
    *,
    feature_columns: Iterable[str] = FEATURE_COLUMNS,
) -> NDArray[np.float64]:
    """Project declared observables. Keys, index, truth and lineage never enter X."""
    schema = validate_feature_columns(feature_columns)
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
        schema = validate_feature_columns(self.feature_columns)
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
    signals.verify()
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
