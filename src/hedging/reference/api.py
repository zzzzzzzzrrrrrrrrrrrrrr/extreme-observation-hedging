"""Estimator-independent reference delivery and provenance."""

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from hedging.domain import ObservationHistory, PairSelection

__all__ = ["ReferenceResult", "ReferenceSpecification"]


@dataclass(frozen=True)
class ReferenceSpecification:
    """Estimator identity and copied scalar parameters, independent of its algorithm."""

    method_id: str
    parameters: Mapping[str, str | int | float | bool | None]

    def __post_init__(self):
        if not isinstance(self.method_id, str) or not self.method_id.strip():
            raise ValueError("Declare a versioned reference method")
        parameters = dict(self.parameters)
        if any(
            not isinstance(k, str)
            or not k.strip()
            or (v is not None and not isinstance(v, (str, int, float, bool)))
            for k, v in parameters.items()
        ):
            raise ValueError("Reference parameters require named scalar values")
        object.__setattr__(self, "parameters", parameters)


@dataclass(frozen=True)
class ReferenceResult:
    """Keyed estimates within an authorized history; next_session is schedule only.

    The delivery owns a pandas deep copy of the producer's table. A reader
    specifies its required estimates and coverage. Methods may retain
    additional diagnostic columns and publish a subset of the authorized keys.
    """

    rows: pd.DataFrame
    source_history: ObservationHistory
    start: object
    end: object
    specification: ReferenceSpecification
    residual_selection: PairSelection
    update_selection: PairSelection
    next_session: object | None = None

    def __post_init__(self):
        history = self.source_history
        clock = history.calendar
        start, end = clock.label(self.start), clock.label(self.end)
        sessions = clock.sessions
        if (start, end) != (sessions[0], sessions[-1]):
            history = history.restrict(start, end)
            sessions = history.calendar.sessions
        if self.next_session is not None:
            following = clock.label(self.next_session)
            scheduled = clock.shift(end, 1)
            if following <= end or (scheduled is not None and following != scheduled):
                raise ValueError(
                    "next_session disagrees with the reference trading clock"
                )
            object.__setattr__(self, "next_session", following)

        rows = self.rows.copy(deep=True)
        keys = ["series_id", "session"]
        if not rows.columns.is_unique or not set(keys).issubset(rows):
            raise ValueError(
                "Reference rows need distinct columns and stock/session keys"
            )
        # Apply the same label rules to independently supplied dates or integer widths.
        if not rows.empty and rows.session.dtype != sessions.dtype:
            rows["session"] = rows.session.map(clock.label)
        ids = pd.Index(rows.series_id.unique())
        expected_ids = history.series_ids
        if (
            not rows.session.isin(sessions).all()
            or not ids.isin(expected_ids).all()
            or (
                len(ids)
                and pd.api.types.infer_dtype(rows.series_id.to_numpy())
                != pd.api.types.infer_dtype(expected_ids.to_numpy())
            )
            or rows.duplicated(keys).any()
        ):
            raise ValueError(
                "Reference keys must be unique and belong to the authorized stocks and sessions"
            )
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "source_history", history)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def market_id(self):
        return self.source_history.market_id
