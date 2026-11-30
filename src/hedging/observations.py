"""Session clocks and point-in-time, provider-independent excess returns."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import hashlib
from numbers import Integral, Real

import numpy as np
import pandas as pd

__all__ = [
    "TradingCalendar",
    "ObservationHistory",
    "PairSelection",
    "prepare_observations",
]


class TradingCalendar:
    """Ordered market closes shared by every series, including suspended stocks."""

    def __init__(self, sessions, *, previous_session=None):
        labels = pd.Index(sessions)
        if labels.empty:
            raise ValueError("The calendar needs at least one session")
        self._dated = pd.api.types.infer_dtype(labels, skipna=True) != "integer"
        self._sessions = self._labels(labels, "calendar").copy(deep=True)
        if not self._sessions.is_unique or not self._sessions.is_monotonic_increasing:
            raise ValueError("Market sessions must be unique and strictly increasing")
        self._previous = (
            None if previous_session is None else self.label(previous_session)
        )
        if self._previous is not None and self._previous >= self._sessions[0]:
            raise ValueError("The previous close must precede the calendar")

        # Hash canonical signed 64-bit values in order. The domain and
        # predecessor markers keep integer labels distinct from date epochs
        # and distinguish a preceding close from a first in-range close.
        kind = "dates-ns" if self._dated else "integers"
        has_previous = self._previous is not None
        digest = hashlib.sha256(f"TradingCalendar/v1/{kind}/{has_previous}".encode())
        ordered = self._sessions
        if has_previous:
            ordered = ordered.insert(0, self._previous)
        digest.update(ordered.to_numpy(dtype="<i8").tobytes())
        self._clock_id = digest.hexdigest()

    def _labels(self, values, name):
        labels = pd.Index(values)
        if labels.empty:
            return pd.Index([], dtype="datetime64[ns]" if self._dated else "int64")
        if labels.hasnans:
            raise ValueError(f"Missing {name} label")
        if self._dated:
            if not isinstance(labels, pd.DatetimeIndex):
                if not all(isinstance(x, (date, str, np.datetime64)) for x in labels):
                    raise ValueError(f"Expected dates for {name}")
                labels = pd.DatetimeIndex(pd.to_datetime(labels, format="ISO8601"))
            if (
                labels.hasnans
                or labels.tz is not None
                or not labels.equals(labels.normalize())
            ):
                raise ValueError(f"{name} must use timezone-free session dates")
            return labels.as_unit("ns")
        if pd.api.types.infer_dtype(labels, skipna=True) != "integer":
            raise ValueError(f"Expected integer session labels for {name}")
        limits = np.iinfo(np.int64)
        if labels.min() < int(limits.min) or int(labels.max()) > int(limits.max):
            raise ValueError(f"{name} exceeds the signed integer clock range")
        return labels.astype("int64", copy=False)

    def label(self, value):
        """Normalize one label of this clock's date or integer family."""
        return self._labels([value], "session")[0]

    @property
    def sessions(self):
        return self._sessions.copy(deep=True)

    @property
    def clock_id(self):
        """Identity of this complete ordered schedule, including its preceding close."""
        return self._clock_id

    @property
    def previous_session(self):
        return self._previous

    def position(self, session):
        label = self.label(session)
        if label not in self._sessions:
            raise ValueError(f"Outside the market calendar: {label}")
        return self._sessions.get_loc(label)

    def shift(self, session, offset):
        """Move in market sessions; return None beyond the supplied clock."""
        if isinstance(offset, bool) or not isinstance(offset, Integral):
            raise ValueError("A horizon is an integer number of market sessions")
        pos = self.position(session) + int(offset)
        if pos == -1:
            return self._previous
        return self._sessions[pos] if 0 <= pos < len(self._sessions) else None


_STATUSES = (
    "absent",
    "observed",
    "missing",
    "invalid",
    "non_session",
    "unverified_interval",
)
_FACT_FIELDS = {"session", "excess_return", "status", "available_at"}


def _series_index(values):
    ids = pd.Index(values, name="series_id")
    if ids.empty or not ids.is_unique or ids.hasnans:
        raise ValueError(
            "Supply unique, present series IDs for the expected population"
        )
    if pd.api.types.infer_dtype(ids, skipna=True) != "integer" and not all(
        isinstance(x, str) and x.strip() for x in ids
    ):
        raise ValueError("Use integer IDs or nonempty string IDs")
    return ids.copy(deep=True)


def _facts(calendar, frame, ids=None):
    stock = ids is not None
    fields = _FACT_FIELDS | ({"series_id", "is_terminal"} if stock else set())
    if not stock and "is_terminal" in frame.columns:
        fields = fields | {"is_terminal"}
    if not frame.columns.is_unique or set(frame.columns) != fields:
        raise ValueError(f"Expected observable fields {sorted(fields)}")
    rows = frame.copy().reset_index(drop=True)
    # pandas propagates attrs through some projections and joins. Only the
    # declared observable fields may cross into a point-in-time view.
    rows.attrs.clear()
    sessions = calendar._labels(rows["session"], "session")
    if not sessions.isin(calendar.sessions).all():
        raise ValueError("Return interval ends outside the supplied clock")
    release = calendar._labels(rows["available_at"], "available_at")
    if (release < sessions).any():
        raise ValueError(
            "A realized return cannot be available before its interval ends"
        )
    if (~release.isin(calendar.sessions) & (release <= calendar.sessions[-1])).any():
        raise ValueError("Use the first market close at which a fact is available")
    rows["session"] = sessions
    rows["available_at"] = (
        pd.array(release, dtype="Int64")
        if pd.api.types.is_integer_dtype(release.dtype)
        else release
    )
    if not rows.status.isin(_STATUSES[1:]).all():
        raise ValueError("Unknown observation status")
    rows["status"] = pd.Categorical(rows.status, categories=_STATUSES)
    observed = rows.status.eq("observed")
    kind = pd.api.types.infer_dtype(rows.excess_return, skipna=True)
    if kind not in {"integer", "floating", "mixed-integer-float", "decimal", "empty"}:
        types = rows.excess_return.dropna().map(type).unique()
        if any(
            not issubclass(t, (Real, Decimal))
            or issubclass(t, (bool, np.bool_, np.timedelta64))
            for t in types
        ):
            raise ValueError(
                "Excess returns must be real numbers expressed in decimals"
            )
    numeric = pd.to_numeric(rows.excess_return, errors="raise").astype("float64")
    if not np.isfinite(numeric[observed]).all() or numeric[~observed].notna().any():
        raise ValueError("Only observed single-session returns carry a finite value")
    rows["excess_return"] = numeric
    keys = ["session"]
    if stock:
        keys = ["series_id", "session"]
        if (
            not rows.empty
            and not _series_index(rows.series_id.unique()).isin(ids).all()
        ):
            raise ValueError("Observation refers to a series outside the population")
    if "is_terminal" not in rows:
        rows["is_terminal"] = False  # Caller declares a continuing market series.
    if pd.api.types.infer_dtype(rows.is_terminal, skipna=True) not in {
        "boolean",
        "empty",
    }:
        raise ValueError("is_terminal must be a boolean or unknown")
    rows["is_terminal"] = rows.is_terminal.astype("boolean")
    exits = rows.loc[rows.is_terminal.fillna(False)]
    if stock:
        ends = exits.set_index("series_id").session
        if not ends.index.is_unique:
            raise ValueError("A series has multiple terminal records")
        if not ends.empty:
            observed_rows = rows[observed & rows.series_id.isin(ends.index)]
            if (observed_rows.session > observed_rows.series_id.map(ends)).any():
                raise ValueError("Observed stock return after a terminal interval")
    elif len(exits) > 1 or (
        len(exits) and (rows.loc[observed, "session"] > exits.session.iloc[0]).any()
    ):
        raise ValueError("Market observations conflict with a terminal interval")
    if calendar.previous_session is None:
        first = observed & rows.session.eq(calendar.sessions[0])
        rows.loc[first, "excess_return"] = np.nan
        rows.loc[first, "status"] = "unverified_interval"
    return rows.set_index(keys, verify_integrity=True).sort_index()


@dataclass(frozen=True, kw_only=True)
class PairSelection:
    """Terminal-state choices for one named research use of observed pairs.

    A continuing leg qualifies. Each switch explicitly admits its named state.
    Use separate selections for residual measurement, updates and formation
    statistics. No selection can supply a missing return or authorize a trade.
    """

    stock_terminal: bool
    stock_unknown: bool
    market_terminal: bool
    market_unknown: bool

    def __post_init__(self):
        switches = (
            self.stock_terminal,
            self.stock_unknown,
            self.market_terminal,
            self.market_unknown,
        )
        if not all(isinstance(switch, (bool, np.bool_)) for switch in switches):
            raise ValueError(
                "Pair selection requires explicit boolean choices for both legs."
            )

    def mask(self, rows: pd.DataFrame) -> pd.Series:
        """Apply this use's choices to a common history view at its own vintage."""
        selected = rows["paired_return_available"].copy()
        for flag, include_terminal, include_unknown in (
            (rows["is_terminal"], self.stock_terminal, self.stock_unknown),
            (rows["market_is_terminal"], self.market_terminal, self.market_unknown),
        ):
            if not include_terminal:
                selected &= ~flag.fillna(False)
            if not include_unknown:
                selected &= flag.notna()
        return selected.astype(bool).rename("pair_selected")


class ObservationHistory:
    """Validated observable vintage with separate stock and common market facts."""

    def __init__(self, calendar, series_ids, stock, market, *, market_id=None):
        self._calendar = calendar
        self._ids = _series_index(series_ids)
        self._market_id = None if market_id is None else _series_index([market_id])[0]
        self._stock = _facts(calendar, stock, self._ids)
        self._market = _facts(calendar, market)

    @property
    def calendar(self):
        return self._calendar

    @property
    def series_ids(self):
        return self._ids.copy(deep=True)

    @property
    def market_id(self):
        """Identity of the supplied market series, if declared by its producer."""
        return self._market_id

    def restrict(self, start, end):
        """Hand off only facts for this inclusive interval released by its last close.

        The preceding scheduled close identifies the first return interval. Its
        return is outside the view. A later own-period release within the view
        remains available to vintage queries at and after its release.
        """
        first, last = self.calendar.position(start), self.calendar.position(end)
        if first > last:
            raise ValueError("The first permitted session must precede or equal end")
        sessions = self.calendar.sessions[first : last + 1]
        clock = TradingCalendar(
            sessions, previous_session=self.calendar.shift(sessions[0], -1)
        )

        def permitted(facts):
            dates = facts.index.get_level_values("session")
            keep = (dates >= sessions[0]) & (facts.available_at <= sessions[-1])
            return facts.loc[keep].reset_index()

        return ObservationHistory(
            clock,
            self.series_ids,
            permitted(self._stock),
            permitted(self._market),
            market_id=self.market_id,
        )

    def market_at_close(self, as_of):
        """Return one row per market session as known by the specified close."""
        end = self.calendar.position(as_of)
        sessions = self.calendar.sessions[: end + 1]
        market = self._market.loc[self._market.available_at <= sessions[-1]]
        return self._leg(market, sessions.rename("session"), "market").reset_index()

    @staticmethod
    def _leg(facts, index, leg):
        aligned = facts.reindex(index).rename(
            columns={
                "excess_return": f"{leg}_excess",
                "status": f"{leg}_status",
                "available_at": f"{leg}_available_at",
                "is_terminal": "market_is_terminal"
                if leg == "market"
                else "is_terminal",
            }
        )
        aligned[f"{leg}_status"] = aligned[f"{leg}_status"].fillna("absent")
        return aligned

    def _view(self, sessions, stock, market):
        keys = pd.MultiIndex.from_product(
            [self._ids, sessions], names=["series_id", "session"]
        )
        result = (
            self._leg(stock, keys, "stock")
            .join(self._leg(market, sessions.rename("session"), "market"), on="session")
            .reset_index()
        )
        # Use the common clock even when this series has no observation that day.
        prev = sessions.to_series().shift(1)
        if pd.api.types.is_integer_dtype(sessions.dtype):
            prev = pd.Series(sessions.array, index=sessions, dtype="Int64").shift(1)
        if self.calendar.previous_session is not None:
            prev.iloc[0] = self.calendar.previous_session
        result["interval_start"] = result.session.map(prev)
        result["paired_return_available"] = result.stock_status.eq(
            "observed"
        ) & result.market_status.eq("observed")
        return result[
            [
                "series_id",
                "session",
                "interval_start",
                "stock_excess",
                "market_excess",
                "stock_status",
                "market_status",
                "stock_available_at",
                "market_available_at",
                "is_terminal",
                "market_is_terminal",
                "paired_return_available",
            ]
        ]

    def at_close(self, as_of):
        """Dense history of expected series/sessions using facts published by as_of."""
        end = self.calendar.position(as_of)
        sessions = self.calendar.sessions[: end + 1]
        cutoff = sessions[-1]
        return self._view(
            sessions,
            self._stock[self._stock.available_at <= cutoff],
            self._market[self._market.available_at <= cutoff],
        )

    def at_session_closes(self):
        """Each row as known at its own close (one causal pass over the clock)."""
        stock = self._stock
        market = self._market
        return self._view(
            self.calendar.sessions,
            stock[stock.available_at <= stock.index.get_level_values("session")],
            market[market.available_at <= market.index],
        )


def prepare_observations(calendar, series_ids, stock, market, *, market_id=None):
    """Build the same observable-only history for a real cohort or synthetic paths."""
    return ObservationHistory(calendar, series_ids, stock, market, market_id=market_id)
