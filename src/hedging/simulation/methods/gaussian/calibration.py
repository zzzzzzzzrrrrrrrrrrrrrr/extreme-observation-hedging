"""Estimate Gaussian baseline inputs from a declared real development period."""

from dataclasses import dataclass
from datetime import date, timedelta
from numbers import Integral
from statistics import NormalDist

import numpy as np
import pandas as pd

from hedging.domain import PairSelection
from hedging.reference import ReferenceResult, ReferenceSpecification

__all__ = [
    "CalibrationPeriod",
    "CalibrationSettings",
    "CalibrationResult",
    "calibrate_simulator",
]


@dataclass(frozen=True, kw_only=True)
class CalibrationPeriod:
    """Inclusive exchange sessions. Initialization can seed the reference fit.

    residual_history_start is the earliest error permitted in a trailing scale
    estimate. Set it to development_start to exclude all initialization errors.
    Market volatility and all sampling anchors use development sessions only.
    """

    initialization_start: object
    residual_history_start: object
    development_start: object
    development_end: object


@dataclass(frozen=True, kw_only=True)
class CalibrationSettings:
    window_sessions: int
    min_residuals: int
    require_month_end_pair: bool

    def __post_init__(self):
        for n in (self.window_sessions, self.min_residuals):
            if isinstance(n, bool) or not isinstance(n, Integral):
                raise ValueError("Residual window and minimum count must be integers.")
        if not 2 <= self.min_residuals <= self.window_sessions:
            raise ValueError("Require 2 <= min_residuals <= window_sessions.")
        if not isinstance(self.require_month_end_pair, bool):
            raise ValueError("Specify whether the month-end pair must be selected.")


@dataclass(frozen=True)
class CalibrationResult:
    """One identified market and one diagnostic row per stock and month-end."""

    records: pd.DataFrame
    market_sd: float
    market_count: int
    market_sessions: int
    market_id: object
    source_id: str
    artifact_id: str
    next_session: pd.Timestamp | None
    period: CalibrationPeriod
    settings: CalibrationSettings
    selection: PairSelection
    reference_specification: ReferenceSpecification
    residual_selection: PairSelection
    update_selection: PairSelection


def _month_ends(calendar, start, end, next_session):
    """Recognize ends from the trading schedule, including truncated extracts."""
    sessions = calendar.sessions
    dev = sessions[(sessions >= start) & (sessions <= end)]
    if next_session is not None:
        successor = calendar.label(next_session)
        if successor <= end:
            raise ValueError("next_session must be the next exchange close after end.")
    elif end.is_month_end:
        successor = end + pd.Timedelta(days=1)
    else:
        raise ValueError(
            "Supply the next scheduled exchange session to distinguish a month-end "
            "from the end of a truncated extract."
        )
    months = dev.append(pd.DatetimeIndex([successor])).to_period("M")
    return dev[months[:-1] != months[1:]]


def calibrate_simulator(
    reference: ReferenceResult,
    *,
    period: CalibrationPeriod,
    settings: CalibrationSettings,
    selection: PairSelection,
    expected_market_id,
    source_id: str,
    artifact_id: str,
    next_session=None,
) -> CalibrationResult:
    """Reuse close-time residuals and updated betas from an identified real input.

    source_id identifies the caller's versioned real extract; the same contract
    accepts real-shaped fixtures. artifact_id identifies this particular calibration
    table and protocol for downstream replay. next_session is schedule information only.
    It is needed when the last supplied close could fall inside a calendar month.
    Market returns use the vintage at the development cutoff. Historical stock
    errors remain those actually measurable at each signal close. A calibration
    selection can exclude an existing error but cannot create an unmeasured one.
    """
    history = reference.source_history
    calendar = history.calendar
    if not isinstance(calendar.sessions, pd.DatetimeIndex):
        raise ValueError("Development calibration requires dated market sessions.")
    if expected_market_id is None or history.market_id != expected_market_id:
        raise ValueError("Calibration needs the identified development hedge market.")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Identify the version of the development input.")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        raise ValueError("Identify the calibration artifact for downstream replay.")
    init, scale_start, start, end = (
        calendar.label(label)
        for label in (
            period.initialization_start,
            period.residual_history_start,
            period.development_start,
            period.development_end,
        )
    )
    sessions = calendar.sessions
    if (init, end) != (reference.start, reference.end) or (init, end) != (
        sessions[0],
        sessions[-1],
    ):
        raise ValueError(
            "Supply only history from the permitted initialization to the development cutoff."
        )
    if scale_start not in sessions or start not in sessions:
        raise ValueError("All calibration boundaries must be exchange sessions.")
    if not init <= scale_start <= start <= end:
        raise ValueError(
            "Invalid initialization, residual-history or development bounds."
        )
    if next_session is None:
        next_session = reference.next_session
    elif (
        reference.next_session is not None
        and calendar.label(next_session) != reference.next_session
    ):
        raise ValueError("next_session disagrees with the supplied trading clock.")
    anchors = _month_ends(calendar, start, end, next_session)
    market = history.market_at_close(end)
    market = market.loc[market.session.between(start, end)]
    usable = market.market_status.eq("observed")
    flags = market.market_is_terminal
    if not selection.market_terminal:
        usable &= ~flags.fillna(False)
    if not selection.market_unknown:
        usable &= flags.notna()
    market_values = market.loc[usable, "market_excess"]
    market_sd = market_values.std(ddof=1)
    if not np.isfinite(market_sd) or market_sd <= 0:
        raise ValueError(
            "Development needs at least two varying eligible market returns."
        )

    columns = [
        "series_id",
        "session",
        "beta_after",
        "residual",
        "paired_return_available",
        "is_terminal",
        "market_is_terminal",
    ]
    rows = reference.rows.loc[:, columns].copy()
    rows.attrs.clear()
    clock = sessions[(sessions >= scale_start) & (sessions <= end)]
    anchor_positions = clock.get_indexer(anchors)
    rows = rows.loc[rows.session.between(scale_start, end)]
    beta = rows.beta_after
    if beta.dtype.kind in "mM" or (
        beta.dtype.kind == "O"
        and any(
            issubclass(t, (date, timedelta, np.datetime64, np.timedelta64))
            for t in beta.dropna().map(type).unique()
        )
    ):
        raise ValueError(
            "Reference beta_after must contain numeric values or missing estimates"
        )
    if set(rows.series_id.unique()) != set(history.series_ids):
        raise ValueError(
            "Reference output is missing an expected stock or contains an extra stock."
        )
    results = []
    mad_unit = NormalDist().inv_cdf(0.75)
    for series_id, stock in rows.groupby("series_id", sort=False, observed=True):
        stock = stock.sort_values("session")
        if not pd.Index(stock.session).equals(clock):
            raise ValueError(
                "Reference output must cover every expected stock/session exactly once."
            )
        selected = selection.mask(stock)
        residuals = stock.residual.where(selected).to_numpy(dtype=float)
        betas = stock.beta_after.to_numpy(dtype=float)
        accepted = selected.to_numpy(dtype=bool)
        for i in anchor_positions:
            window = residuals[max(0, i + 1 - settings.window_sessions) : i + 1]
            values = window[np.isfinite(window)]
            enough = len(values) >= settings.min_residuals
            sd = float(np.std(values, ddof=1)) if enough else np.nan
            mad = (
                np.median(np.abs(values - np.median(values))) / mad_unit
                if enough
                else np.nan
            )
            anchor_ok = bool(accepted[i]) or not settings.require_month_end_pair
            beta_ok = bool(np.isfinite(betas[i]))
            results.append(
                (
                    series_id,
                    clock[i],
                    betas[i],
                    len(values),
                    sd,
                    mad,
                    bool(accepted[i]),
                    anchor_ok and beta_ok and np.isfinite(sd) and sd > 0,
                    anchor_ok and beta_ok and np.isfinite(mad) and mad > 0,
                )
            )
    records = pd.DataFrame.from_records(
        results,
        columns=[
            "series_id",
            "session",
            "beta_after",
            "residual_count",
            "residual_sd",
            "residual_mad",
            "pair_selected",
            "sd_usable",
            "mad_usable",
        ],
    )
    return CalibrationResult(
        records=records,
        market_sd=float(market_sd),
        market_count=len(market_values),
        market_sessions=len(market),
        market_id=history.market_id,
        source_id=source_id,
        artifact_id=artifact_id,
        next_session=None if next_session is None else calendar.label(next_session),
        period=period,
        settings=settings,
        selection=selection,
        reference_specification=reference.specification,
        residual_selection=reference.residual_selection,
        update_selection=reference.update_selection,
    )
