"""Turn unclipped forecasts into research targets at the signal close."""

from dataclasses import replace
from numbers import Integral, Real

import numpy as np
import pandas as pd

from hedging.models.contracts import Forecasts

__all__ = ["hedge_instructions", "revision_targets"]


def _limits(values):
    lo, hi = values
    if (
        not all(
            isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x)
            for x in (lo, hi)
        )
        or lo > hi
    ):
        raise ValueError("Supply finite ordered hedge-ratio limits")
    return lo, hi


def _shift_sessions(calendar, sessions, offset):
    shifted = {s: calendar.shift(s, offset) for s in sessions.unique()}
    dtype = (
        "Int64"
        if pd.api.types.is_integer_dtype(calendar.sessions.dtype)
        else calendar.sessions.dtype
    )
    return pd.array([shifted[s] for s in sessions], dtype=dtype)


def hedge_instructions(forecasts: Forecasts, *, strategy_id, hedge_id, band, limits):
    """Issue a short-positive SPY ratio for the next close, using the t+2 level."""
    forecasts = replace(forecasts)
    lo, hi = _limits(limits)
    valid_hedge = (
        isinstance(hedge_id, str)
        and bool(hedge_id.strip())
        or isinstance(hedge_id, Integral)
        and not isinstance(hedge_id, bool)
    )
    if not isinstance(strategy_id, str) or not strategy_id.strip() or not valid_hedge:
        raise ValueError(
            "An instruction needs strategy and hedge instrument identities"
        )
    if (
        not isinstance(band, Real)
        or isinstance(band, bool)
        or not np.isfinite(band)
        or band < 0
    ):
        raise ValueError("Supply a finite nonnegative ratio band")
    rows = forecasts.rows.loc[forecasts.rows.horizon.eq(2)].copy()
    clock = forecasts.signals.calendar
    rows["execution_session"] = _shift_sessions(clock, rows.signal_session, 1)
    rows["target_ratio"] = rows.beta_level.clip(lo, hi)
    # Strategy, source, instrument and signal close together identify an instruction.
    return rows.assign(strategy_id=strategy_id, hedge_id=hedge_id, band=band)


def revision_targets(forecasts: Forecasts, *, limits):
    """A's common-start target on each signal. Event admission and scoring are external."""
    forecasts = replace(forecasts)
    lo, hi = _limits(limits)
    clock = forecasts.signals.calendar
    signals = forecasts.signals.rows
    rows = forecasts.rows.loc[forecasts.rows.horizon.eq(2)].copy()
    prior = forecasts.rows.loc[
        forecasts.rows.horizon.eq(3),
        ["series_id", "signal_session", "target_session", "beta_level", "status"],
    ].rename(
        columns={
            "signal_session": "prior_signal",
            "target_session": "prior_target",
            "beta_level": "prior_level",
            "status": "prior_status",
        }
    )
    rows["prior_signal"] = _shift_sessions(clock, rows.signal_session, -1)
    rows = rows.merge(
        prior, how="left", on=["series_id", "prior_signal"], validate="one_to_one"
    )
    rows = rows.merge(
        signals[["series_id", "session", "beta_before"]].rename(
            columns={"session": "signal_session"}
        ),
        on=["series_id", "signal_session"],
        how="left",
        validate="one_to_one",
    )
    rows["old_hedge"] = rows.beta_before.clip(lo, hi)
    rows.loc[rows.status.eq("available") & rows.old_hedge.isna(), "status"] = (
        "missing_reference"
    )
    rows.loc[
        rows.status.eq("available") & ~rows.prior_status.eq("available"), "status"
    ] = "missing_prior_forecast"
    ready = rows.status.eq("available")
    if not rows.loc[ready, "target_session"].eq(rows.loc[ready, "prior_target"]).all():
        raise ValueError(
            "Pre- and post-signal forecasts refer to different target sessions"
        )
    rows["target_ratio"] = (
        (rows.old_hedge + rows.beta_level - rows.prior_level).clip(lo, hi).where(ready)
    )
    return rows
