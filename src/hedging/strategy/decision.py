"""Turn unclipped forecasts into research targets at the signal close."""

from collections.abc import Iterable
from numbers import Integral, Real

import numpy as np
import pandas as pd

from hedging.models import Forecasts, ReferenceInputs, Signals

__all__ = ["hedge_instructions", "revision_targets"]


def _limits(values: Iterable[float]) -> tuple[float, float]:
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


def hedge_instructions(
    forecasts: Forecasts,
    *,
    strategy_id: str,
    hedge_id: int | str,
    band: float,
    limits: Iterable[float],
    fallback: Forecasts | None = None,
) -> pd.DataFrame:
    """Issue a short-positive SPY ratio for the next close, using the t+2 level."""
    forecasts.verify()
    if fallback is not None:
        fallback.verify()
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
    for delivery in (forecasts, fallback):
        if delivery is not None and isinstance(delivery.signals, ReferenceInputs):
            if delivery.signals.market_id != hedge_id:
                raise ValueError(
                    "A reference hedge requires the observed market instrument"
                )
    rows = forecasts.rows.loc[forecasts.rows.horizon.eq(2)].copy()
    clock = forecasts.signals.calendar
    rows["execution_session"] = _shift_sessions(clock, rows.signal_session, 1)
    rows["target_ratio"] = rows.beta_level.clip(lo, hi)
    if fallback is not None:
        if (
            fallback.method_id == forecasts.method_id
            or fallback.signals.source_id != forecasts.signals.source_id
            or fallback.signals.calendar.clock_id != clock.clock_id
        ):
            raise ValueError(
                "A named fallback requires the same observation source and clock"
            )
        if isinstance(fallback.signals, Signals) and isinstance(
            forecasts.signals, Signals
        ):
            if (
                fallback.signals.identity != forecasts.signals.identity
                or fallback.signals.content_id != forecasts.signals.content_id
                or fallback.experiment != forecasts.experiment
            ):
                raise ValueError(
                    "Fitted fallback inputs and experiment differ from the primary delivery"
                )
        keys = ["series_id", "signal_session"]
        alternative = fallback.rows.loc[fallback.rows.horizon.eq(2)].set_index(keys)
        expected = pd.MultiIndex.from_frame(rows[keys])
        if (
            len(alternative) != len(expected)
            or not expected.isin(alternative.index).all()
        ):
            raise ValueError(
                "Fallback and primary forecast must cover the same signals"
            )
        alternative = alternative.reindex(expected).reset_index(drop=True)
        rows = rows.reset_index(drop=True)
        use = ~rows.status.eq("available") & alternative.status.eq("available")
        rows["primary_status"] = rows.status
        rows["target_method_id"] = rows.method_id.where(~use, fallback.method_id)
        rows.loc[use, "target_ratio"] = alternative.loc[use, "beta_level"].clip(lo, hi)
        rows.loc[use, "status"] = "available"
        rows["fallback_method_id"] = fallback.method_id
        rows["fallback_status"] = alternative.status
    return rows.assign(
        strategy_id=strategy_id,
        hedge_id=hedge_id,
        band=band,
        limit_low=lo,
        limit_high=hi,
    )


def revision_targets(forecasts: Forecasts, *, limits: Iterable[float]) -> pd.DataFrame:
    """A's common-start target on each signal. Event admission and scoring are external."""
    forecasts.verify()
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
    anchor = (
        forecasts.signals.reference_beta
        if isinstance(forecasts.signals, Signals)
        else signals.beta_before
    )
    rows = rows.merge(
        signals[["series_id", "session"]]
        .assign(beta_before=anchor)
        .rename(columns={"session": "signal_session"}),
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
        (rows.old_hedge + (rows.beta_level - rows.prior_level))
        .clip(lo, hi)
        .where(ready)
    )
    return rows
