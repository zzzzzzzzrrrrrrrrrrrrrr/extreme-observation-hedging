"""Publish the latest causal reference beta at both forecast horizons."""

from collections.abc import Mapping

import pandas as pd

from hedging.reference.api import ReferenceResult
from hedging.models.api import Forecasts, ReferenceInputs, forecast_grid

__all__ = ["carry_forward_levels", "reference_forecasts"]


def reference_forecasts(
    reference: ReferenceResult,
    *,
    calendar,
    source_id,
    reference_spec_id,
    method_id,
    signal_keys=None,
) -> Forecasts:
    """Carry the updated signal-close beta forward on the independent forecast clock."""
    observed_clock = reference.source_history.calendar
    start = max(observed_clock.sessions[0], calendar.sessions[0])
    end = min(observed_clock.sessions[-1], calendar.sessions[-1])
    schedule = calendar.sessions
    sessions = schedule[(schedule >= start) & (schedule <= end)]
    available = observed_clock.sessions
    if sessions.empty or not sessions.equals(
        available[(available >= start) & (available <= end)]
    ):
        raise ValueError("Reference estimate uses a different observation schedule")
    prev = calendar.shift(sessions[0], -1)
    observed_prev = observed_clock.shift(sessions[0], -1)
    if prev is not None and observed_prev is not None and prev != observed_prev:
        raise ValueError("Reference estimate has a different preceding market close")
    if reference.next_session is not None and reference.end in schedule:
        following = calendar.shift(reference.end, 1)
        if following is not None and following != reference.next_session:
            raise ValueError(
                "Reference and forecast clocks disagree on the next market close"
            )
    frame = reference.rows[["series_id", "session", "beta_before", "beta_after"]]
    index = ["series_id", "session"]
    if signal_keys is None:
        expected = pd.MultiIndex.from_product(
            [reference.source_history.series_ids, sessions], names=index
        )
    else:
        expected = pd.MultiIndex.from_frame(signal_keys[index])
        if (
            not len(expected)
            or not expected.is_unique
            or not expected.get_level_values("series_id")
            .isin(reference.source_history.series_ids)
            .all()
            or not expected.get_level_values("session").isin(sessions).all()
        ):
            raise ValueError("Invalid requested reference signal keys")
    keyed = frame.set_index(index, verify_integrity=True)
    if not expected.isin(keyed.index).all():
        raise ValueError("Reference delivery is missing a requested stock/session")
    frame = keyed.reindex(expected).reset_index()
    inputs = ReferenceInputs(
        frame, calendar, source_id, reference_spec_id, market_id=reference.market_id
    )
    return carry_forward_levels(inputs, method_id=method_id)


def carry_forward_levels(
    inputs: ReferenceInputs, *, method_id: str, provenance: Mapping | None = None
) -> Forecasts:
    """Publish signal-close levels from a prepared reference on its forecast clock."""
    grid = forecast_grid(inputs)
    levels = inputs.rows.rename(
        columns={"session": "signal_session", "beta_after": "beta_level"}
    )
    grid = grid.merge(
        levels[["series_id", "signal_session", "beta_level"]],
        on=["series_id", "signal_session"],
        validate="many_to_one",
    )
    grid.loc[grid.status.eq("available") & grid.beta_level.isna(), "status"] = (
        "missing_reference"
    )
    grid["beta_level"] = grid.beta_level.where(grid.status.eq("available"))
    return Forecasts(
        inputs,
        None,
        method_id,
        grid,
        {
            "reference_spec_id": inputs.reference_spec_id,
            "forecast_rule": "carry_post_update",
            **(provenance or {}),
        },
    )
