"""Common-event selection and fixed-coefficient diagnostic losses."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from .coverage import (
    DAY_KEY,
    EVENT_KEY,
    _SCOPE,
    _identity,
    _keys,
    _numbers,
    _paired,
    _scope_frame,
    reconcile,
)

__all__ = [
    "select_events",
    "expected_event_keys",
    "score_revisions",
    "paired_event_losses",
    "revision_loss_units",
    "EventEvaluation",
]


def _horizons(values):
    hs = tuple(values)
    if (
        not hs
        or any(not isinstance(h, Integral) or isinstance(h, bool) or h < 1 for h in hs)
        or len(set(hs)) != len(hs)
    ):
        raise ValueError("Specify distinct positive integer scoring horizons")
    return hs


def select_events(expected, features, *, calendar, cooldown_sessions, cooldown_scope):
    """Apply a causal cooldown to M2's strict absolute-residual event indicator.

    Per-stock cooldown starts on that stock's accepted signal. Calendar-wide
    cooldown accepts all candidates on an accepted date together. A date k
    sessions after an acceptance is blocked for 1 <= k <= cooldown_sessions.
    Pass earlier candidate sessions explicitly if cooldown carries into a split.
    """
    if (
        isinstance(cooldown_sessions, bool)
        or not isinstance(cooldown_sessions, Integral)
        or cooldown_sessions < 0
    ):
        raise ValueError("Supply a nonnegative number of cooldown sessions")
    if cooldown_scope not in {"per_stock", "calendar"}:
        raise ValueError("Choose per_stock or calendar cooldown")
    expected = _scope_frame(expected)
    _keys(expected, DAY_KEY, "Expected event search grid")
    _keys(features, DAY_KEY, "Common causal features")
    if "clock_id" in expected and not expected.clock_id.eq(calendar.clock_id).all():
        raise ValueError("Event grid uses another market clock")
    _identity(expected, features, DAY_KEY)
    if not pd.api.types.is_bool_dtype(features.is_extreme):
        raise ValueError("is_extreme must use the common boolean feature contract")
    rows = expected.merge(
        features[DAY_KEY + ["is_extreme"]],
        on=DAY_KEY,
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    if not rows["_merge"].eq("both").all():
        raise ValueError("Omitted feature row on the expected event search grid")
    positions = calendar.sessions.get_indexer(rows.session)
    if (positions < 0).any():
        raise ValueError("Event search contains a session outside the declared clock")
    rows["event_status"] = np.where(
        rows.is_extreme.isna(), "reference_unavailable", "ordinary"
    )
    flags = rows.is_extreme.fillna(False)
    rows.loc[flags, "event_status"] = "cooldown"
    candidates = rows.loc[flags, DAY_KEY].assign(
        position=positions[flags.to_numpy(dtype=bool)]
    )
    candidates = candidates.sort_values("position", kind="stable")
    if cooldown_scope == "calendar":
        next_position = -1
        accepted_dates = []
        for position in candidates.position.unique():
            if position >= next_position:
                accepted_dates.append(position)
                next_position = position + cooldown_sessions + 1
        accepted = candidates.index[candidates.position.isin(accepted_dates)]
    else:
        next_positions = {}
        accepted = []
        for row in candidates.itertuples():
            if row.position >= next_positions.get(row.series_id, -1):
                accepted.append(row.Index)
                next_positions[row.series_id] = row.position + cooldown_sessions + 1
    rows.loc[accepted, "event_status"] = "accepted"
    return rows.drop(columns="_merge").rename(columns={"session": "signal_session"})


def expected_event_keys(events, horizons):
    """Expand causally accepted events before inspecting any method or outcome."""
    hs = _horizons(horizons)
    events = _scope_frame(events)
    _keys(events, ["series_id", "signal_session"], "Common events")
    cols = [
        "series_id",
        "signal_session",
        *[c for c in _SCOPE if c in events],
    ]
    grid = events.loc[events.event_status.eq("accepted"), cols].merge(
        pd.DataFrame({"scoring_horizon": hs}), how="cross"
    )
    grid.attrs["scoring_horizons"] = hs
    return grid


def _declared_method(rows):
    if "method_id" not in rows and "method_id" not in rows.attrs:
        return None
    method = rows.attrs.get("method_id")
    if "method_id" in rows and not rows.empty:
        ids = rows.method_id
        if (
            not ids.map(
                lambda value: isinstance(value, str) and bool(value.strip())
            ).all()
            or ids.nunique() != 1
        ):
            raise ValueError("Revision records must retain one nonempty method_id")
        if "method_id" in rows.attrs and method != ids.iloc[0]:
            raise ValueError("Conflicting row and batch method_id")
        method = ids.iloc[0]
    if not isinstance(method, str) or not method.strip():
        raise ValueError("A declared method_id must be a nonempty string")
    return method


def score_revisions(
    events, revisions, outcomes, *, calendar, horizons, split_end, window_admission
):
    """Score one method's fixed-ratio, zero-band diagnostic on the common events.

    Outcomes have series_id, session, stock_excess, market_excess, and status.
    Supply independent reason codes for unavailable returns, including suspended
    and terminal observations. Ratios come from the strategy decision boundary.
    """
    if window_admission not in {"by_horizon", "common_longest"}:
        raise ValueError(
            "Choose by_horizon or common_longest for event-window admission"
        )
    hs = _horizons(horizons)
    schedule = expected_event_keys(events, hs)
    if "clock_id" in events and not events.clock_id.eq(calendar.clock_id).all():
        raise ValueError("Expected events use another market clock")
    signal_keys = ["series_id", "signal_session"]
    _keys(revisions, signal_keys, "Revision targets")
    _identity(events, revisions, signal_keys)
    _keys(outcomes, DAY_KEY, "Outcome table")
    _identity(events.rename(columns={"signal_session": "session"}), outcomes, DAY_KEY)
    cutoff = calendar.position(split_end)
    sessions = calendar.sessions
    values = _scope_frame(outcomes).set_index(DAY_KEY)
    method = _declared_method(revisions)
    actions = revisions.set_index(signal_keys)
    result = schedule.copy()
    if method is not None:
        result["method_id"] = method
        result.attrs["method_id"] = method
    result["status"] = "available"
    result["revision_status"] = "available"
    result["outcome_status"] = "available"
    for col in (
        "old_hedge",
        "target_ratio",
        "hedged_mse",
        "hold_mse",
        "loss_difference",
    ):
        result[col] = np.nan
    first_dates, last_dates = [], []
    for i, event in enumerate(schedule.itertuples(index=False)):
        sid, signal, h = event.series_id, event.signal_session, event.scoring_horizon
        check_h = max(hs) if window_admission == "common_longest" else h
        pos = calendar.position(signal)
        first, last = pos + 2, pos + 1 + h
        first_dates.append(sessions[first] if first < len(sessions) else None)
        last_dates.append(sessions[last] if last < len(sessions) else None)
        if pos > cutoff:
            raise ValueError("Event search exceeds the declared split")
        key = (sid, signal)
        if key not in actions.index:
            raise ValueError(f"Omitted revision for an accepted event {key}")
        action = actions.loc[key]
        if not isinstance(action.status, str) or not action.status.strip():
            raise ValueError(f"Missing revision status at {key}")
        result.at[i, "revision_status"] = action.status
        result.at[i, "old_hedge"] = action.old_hedge
        result.at[i, "target_ratio"] = action.target_ratio
        if pos + 1 + check_h > cutoff:
            result.loc[i, ["status", "outcome_status"]] = "outside_window"
            continue
        if action.status == "available" and (
            pd.isna(action.prior_signal)
            or action.prior_signal != calendar.shift(signal, -1)
            or pd.isna(action.prior_target)
            or action.prior_target != sessions[first]
            or pd.isna(action.target_session)
            or action.target_session != sessions[first]
            or pd.isna(action.old_hedge)
            or pd.isna(action.target_ratio)
            or not np.isfinite([action.old_hedge, action.target_ratio]).all()
        ):
            raise ValueError(
                "Revision needs finite ratios and both forecasts for exactly t+2"
            )
        window_keys = pd.MultiIndex.from_product(
            [[sid], sessions[first : first + check_h]], names=DAY_KEY
        )
        indices = values.index.get_indexer(window_keys)
        if (indices < 0).any():
            raise ValueError(
                f"Omitted realized outcome at {window_keys[indices < 0][0]}"
            )
        window = values.iloc[indices]
        for field in _SCOPE:
            if (
                field in window
                and hasattr(event, field)
                and not window[field].eq(getattr(event, field)).all()
            ):
                raise ValueError(f"Realized outcomes have a different {field}")
        if (
            not window.status.astype(object)
            .map(lambda value: isinstance(value, str) and bool(value.strip()))
            .all()
        ):
            raise ValueError("Every realized interval needs a documented status")
        unavailable = window.loc[~window.status.eq("available")]
        if not unavailable.empty:
            result.loc[i, ["status", "outcome_status"]] = unavailable.status.iloc[0]
            continue
        returns = _numbers(
            window[["stock_excess", "market_excess"]].iloc[:h].copy(),
            ["stock_excess", "market_excess"],
            allow_missing=False,
        )
        if pd.notna(action.old_hedge):
            hold = (
                (returns.stock_excess - action.old_hedge * returns.market_excess)
                .pow(2)
                .mean()
            )
            result.at[i, "hold_mse"] = hold
        if action.status != "available":
            result.at[i, "status"] = action.status
            continue
        revised = (
            (returns.stock_excess - action.target_ratio * returns.market_excess)
            .pow(2)
            .mean()
        )
        result.at[i, "hedged_mse"] = revised
        result.at[i, "loss_difference"] = revised - hold
    date_type = (
        "Int64" if pd.api.types.is_integer_dtype(sessions.dtype) else sessions.dtype
    )
    result["first_score_session"] = pd.array(first_dates, dtype=date_type)
    result["last_score_session"] = pd.array(last_dates, dtype=date_type)
    return result


@dataclass(frozen=True)
class EventEvaluation:
    coverage: pd.DataFrame
    paired: pd.DataFrame
    summary: pd.DataFrame
    combined: pd.DataFrame


def revision_loss_units(
    paired: pd.DataFrame, measures, *, weighting: str
) -> pd.DataFrame:
    """Return one observation per paired event or event date for each method and horizon."""
    keys = ["method", "scoring_horizon", "signal_session"]
    if weighting == "equal_event":
        return paired
    if weighting == "equal_date":
        return paired.groupby(keys, as_index=False)[list(measures)].mean()
    raise ValueError("Choose equal_event or equal_date weighting")


def paired_event_losses(
    expected, results, *, allowed_exclusions, weighting, horizon_weights=None
):
    """Summarize windows per scoring horizon, with explicit optional horizon weights.

    An equal-event mean and an equal-date mean answer different questions.
    Loss differences are revised minus retained common-start squared loss.
    """
    coverage = reconcile(
        expected, results, keys=EVENT_KEY, allowed_exclusions=allowed_exclusions
    )
    declared = {name: _declared_method(frame) for name, frame in results.items()}
    have_ids = any(method is not None for method in declared.values())
    if have_ids:
        coverage["method_id"] = coverage.method.map(declared)
    keys = _paired(coverage, EVENT_KEY)
    fields = ["old_hedge", "hedged_mse", "hold_mse"]
    methods = []
    for name, result in results.items():
        paired = keys.merge(result, on=EVENT_KEY, how="left", validate="one_to_one")
        paired = _numbers(paired, fields, allow_missing=False)
        if (paired[["hedged_mse", "hold_mse"]] < 0).any().any():
            raise ValueError("Squared losses must be nonnegative")
        methods.append(
            paired.assign(
                method=name, loss_difference=paired.hedged_mse - paired.hold_mse
            )
        )
    paired = pd.concat(methods, ignore_index=True)
    if (paired.groupby(EVENT_KEY)[["old_hedge", "hold_mse"]].nunique() > 1).any().any():
        raise ValueError(
            "Methods must use the same old hedge and the same realized hold loss"
        )
    measures = ["hedged_mse", "hold_mse", "loss_difference"]
    hkey = ["method", "scoring_horizon"]
    scores = revision_loss_units(paired, measures, weighting=weighting)
    summary = scores.groupby(hkey)[measures].mean()
    summary["paired_events"] = paired.groupby(hkey).size()
    h_values = sorted(
        expected.attrs.get("scoring_horizons", expected.scoring_horizon.unique())
    )
    index = pd.MultiIndex.from_product([results, h_values], names=hkey)
    summary = summary.reindex(index)
    summary["paired_events"] = summary.paired_events.fillna(0).astype(int)
    combined = pd.DataFrame()
    if horizon_weights is not None:
        w = pd.Series(horizon_weights, dtype=float)
        if (
            not w.index.is_unique
            or set(w.index) != set(h_values)
            or not np.isfinite(w).all()
            or (w < 0).any()
            or not w.gt(0).any()
        ):
            raise ValueError(
                "Declare exactly one nonnegative weight for every expected horizon"
            )
        w = w[w > 0] / w.max()
        w = w / w.sum()
        by_method = {}
        for method in results:
            by_method[method] = (
                summary.loc[method, measures]
                .loc[w.index]
                .mul(w, axis=0)
                .sum(skipna=False)
            )
        combined = (
            pd.DataFrame.from_dict(by_method, orient="index")
            .rename_axis("method")
            .reset_index()
        )
    summary = summary.reset_index()
    if have_ids:
        paired["method_id"] = paired.method.map(declared)
        summary["method_id"] = summary.method.map(declared)
        if not combined.empty:
            combined["method_id"] = combined.method.map(declared)
    return EventEvaluation(coverage, paired, summary, combined)
