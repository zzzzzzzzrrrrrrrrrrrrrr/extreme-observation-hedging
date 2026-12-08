"""Over- and under-capture of the true beta change after a known simulated event.

For each event path and horizon h (sessions after the event session tau):

    estimate_change = beta_after[tau + h] - beta_after[tau - 1]
    true_change     = true_beta[tau + h]  - true_beta[tau - 1]

The event's direction is the sign of its *pull*, the beta that would explain
the event-day surprise: ``beta_jump[tau] + additive_shock[tau] / x[tau]``.
With ``gap = sign(pull) * (estimate_change - true_change)``:

* over-capture  = max(gap, 0): the estimate moved further toward the event
  than the true beta did (for example, revising after a temporary shock);
* under-capture = max(-gap, 0): it moved less than the true beta did (for
  example, lagging a permanent beta jump).

Both are in beta units and need simulation truth. ``capture_ratio`` is
estimate_change / true_change when the true beta changed.
"""

import numpy as np
import pandas as pd

from .coverage import _keys, _numbers

__all__ = ["score_capture", "summarize_capture"]

_TINY = 1e-12


def score_capture(estimates, truth, events, *, horizons):
    """Score one method's capture of the true beta change on each event path.

    estimates: series_id, session, beta_after (for example ReferenceResult.rows).
    truth: series_id, session, mechanism, true_beta, beta_jump, additive_shock,
    market_excess. events: series_id, event_session. Sessions are compared by
    position within each path's own ordered truth sessions.
    """
    hs = tuple(horizons)
    if not hs or any(
        isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 0 for h in hs
    ):
        raise ValueError("Specify nonnegative integer horizons")
    day = ["series_id", "session"]
    _keys(estimates, day, "Capture estimates")
    _keys(truth, day, "Capture truth")
    _keys(events, ["series_id"], "Capture events")
    needed = {"mechanism", "true_beta", "beta_jump", "additive_shock", "market_excess"}
    if not needed <= set(truth) or "beta_after" not in estimates:
        raise ValueError("Truth or estimates lack the capture columns")
    _numbers(truth, ["true_beta", "beta_jump", "additive_shock"], allow_missing=False)
    _numbers(estimates, ["beta_after"], allow_missing=True)

    estimate = estimates.set_index(day).beta_after
    rows = []
    for event in events.itertuples(index=False):
        path = truth.loc[truth.series_id.eq(event.series_id)].sort_values("session")
        sessions = list(path.session)
        if event.event_session not in sessions:
            raise ValueError(f"Event session missing from truth for {event.series_id}")
        tau = sessions.index(event.event_session)
        if tau == 0:
            raise ValueError("An event needs a preceding session")
        x = path.market_excess.iloc[tau]
        pull = path.beta_jump.iloc[tau] + (
            path.additive_shock.iloc[tau] / x if x else 0.0
        )
        direction = float(np.sign(pull)) if abs(pull) > _TINY else 0.0
        before = estimate.get((event.series_id, sessions[tau - 1]), np.nan)
        for h in hs:
            row = dict(
                series_id=event.series_id,
                mechanism=path.mechanism.iloc[0],
                event_session=event.event_session,
                horizon=h,
                event_pull=pull,
            )
            if tau + h >= len(sessions):
                rows.append(row | dict(status="beyond_path"))
                continue
            after = estimate.get((event.series_id, sessions[tau + h]), np.nan)
            true_change = path.true_beta.iloc[tau + h] - path.true_beta.iloc[tau - 1]
            change = after - before
            if not np.isfinite(change):
                status = "estimate_unavailable"
            elif direction == 0:
                status = "no_direction"
            else:
                status = "available"
            gap = (
                direction * (change - true_change) if status == "available" else np.nan
            )
            rows.append(
                row
                | dict(
                    status=status,
                    estimate_change=change,
                    true_change=true_change,
                    over_capture=max(gap, 0.0) if status == "available" else np.nan,
                    under_capture=max(-gap, 0.0) if status == "available" else np.nan,
                    capture_ratio=change / true_change
                    if abs(true_change) > _TINY
                    else np.nan,
                )
            )
    return pd.DataFrame(rows)


def summarize_capture(scores, by=("mechanism", "horizon")):
    """Mean over/under-capture and median capture ratio on available rows.

    Add a ``method`` column to scores from several methods and include it in by.
    """
    available = scores.loc[scores.status.eq("available")]
    return (
        available.groupby(list(by), sort=True)
        .agg(
            paths=("series_id", "size"),
            estimate_change=("estimate_change", "mean"),
            true_change=("true_change", "mean"),
            over_capture=("over_capture", "mean"),
            under_capture=("under_capture", "mean"),
            capture_ratio=("capture_ratio", "median"),
        )
        .reset_index()
    )
