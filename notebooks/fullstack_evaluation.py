"""Evaluation calls for the current full-stack development experiment.

Imports do not read inputs or run research. Alarm calibration operates on final
probabilities and does not gate the daily hedge. Event scoring uses one realized
return interval (scoring_horizon=1), whereas model forecasts use horizons 2/3.
"""

from math import ceil
from numbers import Integral

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.evaluation import (
    evaluate_replays,
    expected_event_keys,
    expected_sessions,
    paired_event_losses,
    revision_loss_units,
    score_revisions,
    select_events,
)
from hedging.strategy import replay_returns, revision_targets

from fullstack_models import DIRECT_METHOD, EW_METHOD, MIXTURE_METHOD, make_instructions


STATES = tuple(MECHANISMS)
WINDOW = 22
ALPHA = 0.05


def _probability_values(frame):
    values = frame.loc[:, STATES].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError("Every scored row needs four finite normalized probabilities")
    return values


def _alarm_paths(frame, *, assessment):
    keys = ["family_id", "mechanism", "offset"]
    required = [*keys, "innovation_group_id", *STATES]
    if not frame.columns.is_unique or not set(required).issubset(frame):
        raise ValueError("Alarm rows lack their family, group, offset or probabilities")
    if frame.empty or frame[required[:4]].isna().any().any():
        raise ValueError("Alarm identities cannot be empty or missing")
    if frame.duplicated(keys).any() or not frame.mechanism.isin(STATES).all():
        raise ValueError("Duplicate alarm keys or an unknown mechanism")
    if (
        not pd.api.types.is_integer_dtype(frame.offset)
        or pd.api.types.is_bool_dtype(frame.offset)
        or not frame.offset.between(0, WINDOW - 1).all()
    ):
        raise ValueError("Alarm offsets must be integer sessions from 0 through 21")
    _probability_values(frame)
    paths = frame.groupby(["family_id", "mechanism"], sort=False, observed=True)
    if not paths.size().eq(WINDOW).all():
        raise ValueError("Every family/mechanism must contain all 22 signal sessions")
    groups = frame.groupby("family_id", sort=False).innovation_group_id
    if not groups.nunique().eq(1).all():
        raise ValueError("A family cannot change its shared-innovation group")
    family_ids = pd.Index(frame.family_id.drop_duplicates(), name="family_id")
    expected_states = STATES if assessment else ("N",)
    states_by_family = frame.groupby("family_id", sort=False).mechanism.agg(set)
    if not states_by_family.map(lambda x: set(expected_states).issubset(x)).all():
        raise ValueError(
            "Every assessment family needs four states; calibration needs N"
        )
    selected = frame.loc[frame.mechanism.isin(expected_states)]
    index = pd.MultiIndex.from_product(
        [family_ids, expected_states, range(WINDOW)], names=keys
    )
    scores = selected.set_index(keys).B.reindex(index).to_numpy(dtype=float)
    scores = scores.reshape(len(family_ids), len(expected_states), WINDOW)
    group_ids = groups.first().reindex(family_ids).to_numpy()
    return family_ids, group_ids, scores


def _threshold(maxima):
    rank = ceil((1 - ALPHA) * (len(maxima) + 1))
    if rank > len(maxima):
        raise ValueError("Too few N paths for the prespecified finite 5% threshold")
    return float(np.partition(maxima, rank - 1)[rank - 1]), rank


def _group_indices(group_ids):
    indices = pd.Series(np.arange(len(group_ids))).groupby(group_ids, sort=False)
    return [group.to_numpy() for _, group in indices]


def _draw_groups(groups, rng):
    return np.concatenate(
        [groups[i] for i in rng.integers(len(groups), size=len(groups))]
    )


def _alarms(scores, threshold):
    hit = scores > threshold
    any_hit = hit.any(axis=2)
    delay = np.where(any_hit, hit.argmax(axis=2), WINDOW)
    return any_hit, delay


def alarm_summary(
    calibration_probability_rows,
    assessment_probability_rows,
    *,
    draws=999,
    confidence=0.95,
    seed=2026120811,
):
    """Calibrate pathwise N alarms and resample complete innovation groups.

    The two independent roles are resampled separately on each draw. Every
    assessment sibling shares its sampled family occurrence, and the cutoff is
    recomputed from that draw's calibration N maxima. Intervals condition on the
    already fitted model, law and supplied market design; no model is refitted.
    """
    if (
        isinstance(draws, bool)
        or not isinstance(draws, Integral)
        or draws < 2
        or not 0 < confidence < 1
        or isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or seed < 0
    ):
        raise ValueError("Declare at least two draws, a confidence level and a seed")
    cal_ids, cal_groups, calibration = _alarm_paths(
        calibration_probability_rows, assessment=False
    )
    ids, group_ids, scores = _alarm_paths(assessment_probability_rows, assessment=True)
    if set(cal_ids).intersection(ids) or set(cal_groups).intersection(group_ids):
        raise ValueError(
            "Calibration and assessment must have independent families/groups"
        )
    maxima = calibration[:, 0].max(axis=1)
    threshold, rank = _threshold(maxima)
    hit, delay = _alarms(scores, threshold)
    per_family = pd.MultiIndex.from_product(
        [ids, STATES], names=["family_id", "mechanism"]
    ).to_frame(index=False)
    per_family["innovation_group_id"] = np.repeat(group_ids, len(STATES))
    per_family["maximum_B_score"] = scores.max(axis=2).reshape(-1)
    per_family["alarm"] = hit.reshape(-1)
    per_family["capped_delay"] = delay.reshape(-1)
    per_family["first_alarm_offset"] = per_family.capped_delay.where(per_family.alarm)
    per_family["threshold"] = threshold
    summary = pd.DataFrame(
        {
            "mechanism": STATES,
            "families": len(ids),
            "alarms": hit.sum(axis=0),
            "alarm_rate": hit.mean(axis=0),
            "mean_capped_delay": delay.mean(axis=0),
            "threshold": threshold,
        }
    )
    calibration_groups = _group_indices(cal_groups)
    assessment_groups = _group_indices(group_ids)
    if min(len(calibration_groups), len(assessment_groups)) < 2:
        raise ValueError("Uncertainty requires at least two groups in each role")
    rng = np.random.default_rng(seed)
    estimates = np.empty((draws, len(STATES), 2))
    for draw in range(draws):
        cal_selection = _draw_groups(calibration_groups, rng)
        assessment_selection = _draw_groups(assessment_groups, rng)
        cutoff, _ = _threshold(maxima[cal_selection])
        sampled_hit, sampled_delay = _alarms(scores[assessment_selection], cutoff)
        estimates[draw, :, 0] = sampled_hit.mean(axis=0)
        estimates[draw, :, 1] = sampled_delay.mean(axis=0)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(estimates, [tail, 1 - tail], axis=0)
    intervals = []
    for state_index, state in enumerate(STATES):
        for metric_index, metric in enumerate(("alarm_rate", "mean_capped_delay")):
            intervals.append(
                {
                    "mechanism": state,
                    "metric": metric,
                    "estimate": float(summary.iloc[state_index][metric]),
                    "lower": float(lower[state_index, metric_index]),
                    "upper": float(upper[state_index, metric_index]),
                    "confidence": confidence,
                    "draws": draws,
                    "seed": seed,
                }
            )
    return {
        "threshold": threshold,
        "threshold_rank": rank,
        "calibration_families": len(cal_ids),
        "calibration_maxima": pd.DataFrame(
            {
                "family_id": cal_ids,
                "innovation_group_id": cal_groups,
                "maximum_B_score": maxima,
            }
        ),
        "per_family": per_family,
        "summary": summary,
        "intervals": pd.DataFrame(intervals),
    }


def probability_diagnostics(raw, calibrated, truth, *, keys=None):
    """Score matched development rows, with equal class mass unless weights supplied.

    Pass an optional nonnegative ``effective_weight`` column in truth to retain
    an already declared evaluation population. Brier is the sum across four
    classes. True-state zero probabilities are counted and floored only at the
    smallest positive normal float for numerical log-loss reporting.
    """
    if keys is None:
        options = (
            ["series_id", "session"],
            ["series_id", "signal_session"],
            ["family_id", "mechanism", "offset"],
        )
        keys = next(
            (
                key
                for key in options
                if all(set(key).issubset(x) for x in (raw, calibrated, truth))
            ),
            None,
        )
    if not keys or "mechanism" not in truth:
        raise ValueError("Supply explicit matching keys and true simulation mechanisms")
    keys = list(keys)
    for frame in (raw, calibrated, truth):
        if (
            not frame.columns.is_unique
            or not set(keys).issubset(frame)
            or frame[keys].isna().any().any()
            or frame.duplicated(keys).any()
        ):
            raise ValueError("Probability diagnostics require unique complete keys")
    if truth.empty or set(truth.mechanism) != set(STATES):
        raise ValueError(
            "The declared four-class diagnostic population needs all states"
        )
    expected = pd.MultiIndex.from_frame(truth[keys])
    base = truth.reset_index(drop=True).copy()
    if "effective_weight" in base:
        weights = base.effective_weight.to_numpy(dtype=float)
    else:
        counts = base.groupby("mechanism").mechanism.transform("size")
        weights = 1 / (len(STATES) * counts.to_numpy(dtype=float))
    if not np.isfinite(weights).all() or (weights < 0).any() or not weights.sum() > 0:
        raise ValueError("Probability diagnostics require finite nonnegative weights")
    weights = weights / weights.sum()
    target = np.column_stack([base.mechanism.eq(state) for state in STATES])
    rows, summary = [], []
    for stage, frame in (("raw", raw), ("calibrated", calibrated)):
        indexed = frame.set_index(keys)
        if len(indexed) != len(expected) or not expected.isin(indexed.index).all():
            raise ValueError("Raw, calibrated and truth keys must match exactly")
        matched = indexed.reindex(expected).reset_index()
        if "mechanism" in matched and not matched.mechanism.eq(base.mechanism).all():
            raise ValueError("Probability and supervision mechanisms disagree")
        values = _probability_values(matched)
        assigned = values[target]
        scored = base[keys].copy()
        scored["mechanism"] = base.mechanism
        scored["stage"] = stage
        scored["effective_weight"] = weights
        scored["zero_true_probability"] = assigned == 0
        scored["log_loss"] = -np.log(np.maximum(assigned, np.finfo(float).tiny))
        scored["brier"] = ((values - target) ** 2).sum(axis=1)
        rows.append(scored)
        for state in ("all", *STATES):
            use = (
                np.ones(len(base), dtype=bool)
                if state == "all"
                else base.mechanism.eq(state).to_numpy()
            )
            w = weights[use]
            if not w.sum() > 0:
                raise ValueError("Every declared state needs positive scoring weight")
            summary.append(
                {
                    "stage": stage,
                    "mechanism": state,
                    "rows": int(use.sum()),
                    "log_loss": float(
                        np.average(scored.log_loss.to_numpy()[use], weights=w)
                    ),
                    "brier": float(np.average(scored.brier.to_numpy()[use], weights=w)),
                    "zero_true_probabilities": int(
                        scored.zero_true_probability.to_numpy()[use].sum()
                    ),
                }
            )
    return {
        "rows": pd.concat(rows, ignore_index=True),
        "summary": pd.DataFrame(summary),
    }


def replay_and_revisions(
    history,
    reference,
    feature_frame,
    predictions,
    *,
    policy,
    first,
    last,
    score_first,
    score_last,
    events_first,
    events_last,
    selection,
    source_id,
    execution_facts,
    expected_signals,
):
    """Call existing decision, replay and common-start event evaluators.

    ``execution_facts`` must explicitly supply stock_can_trade/market_can_trade
    on every replay stock/session; return availability never implies tradability.
    ``expected_signals`` is the independently declared inference schedule. It
    can omit initialization and tail sessions but cannot omit missing outputs.
    Predictions include the pre-event h3 forecast. Continuous hedges use h2;
    revision_targets adds the h2-minus-prior-h3 revision to the common EW anchor.
    The event's scoring_horizon=1 denotes its single realized t+2 interval.
    """
    clock = history.calendar
    start, end = clock.position(first), clock.position(last)
    score_start, score_end = clock.position(score_first), clock.position(score_last)
    event_start, event_end = clock.position(events_first), clock.position(events_last)
    if not (
        start < score_start <= score_end <= end
        and start < event_start <= event_end <= score_end
    ):
        raise ValueError(
            "Initialize before scoring/events and keep windows within replay"
        )
    methods = (MIXTURE_METHOD, DIRECT_METHOD, EW_METHOD)
    if set(predictions.forecasts) != set(methods) or history.market_id is None:
        raise ValueError("Supply the three approved forecasts and an identified hedge")
    if reference.source_history.calendar.clock_id != clock.clock_id:
        raise ValueError("Reference and replay clocks differ")
    if (
        policy.stock_cost_bps
        or policy.hedge_cost_bps
        or policy.exit_hedge != "first_tradable_close"
    ):
        raise ValueError(
            "This return-only protocol uses zero costs and first-tradable exit"
        )
    for forecast in predictions.forecasts.values():
        forecast.verify()
        if (
            forecast.signals.source_id != source_id
            or forecast.signals.calendar.clock_id != clock.clock_id
        ):
            raise ValueError("Prediction source or calendar differs from replay")
    keys = ["series_id", "session"]
    grid = expected_sessions(clock, history.series_ids, first=first, last=last).assign(
        source_id=source_id
    )
    facts = history.at_session_closes()
    trade_columns = [*keys, "stock_can_trade", "market_can_trade"]
    if (
        not set(trade_columns).issubset(execution_facts)
        or execution_facts.duplicated(keys).any()
    ):
        raise ValueError("Supply unique explicit execution facts")
    facts = grid[keys].merge(facts, on=keys, how="left", validate="one_to_one")
    facts = facts.merge(
        execution_facts[trade_columns], on=keys, how="left", validate="one_to_one"
    )
    flags = facts[["stock_can_trade", "market_can_trade"]]
    if flags.isna().any().any() or not all(
        pd.api.types.is_bool_dtype(t) for t in flags.dtypes
    ):
        raise ValueError("Every replay session requires boolean execution facts")
    instructions, instruction_audit = make_instructions(
        predictions, hedge_id=history.market_id, limits=policy.limits, band=0.0
    )
    planned_signals = tuple(clock.label(day) for day in expected_signals)
    positions = [clock.position(day) for day in planned_signals]
    if (
        not positions
        or positions != sorted(set(positions))
        or positions[0] < start
        or positions[-1] >= end
    ):
        raise ValueError(
            "Declare ordered unique inference sessions within [first, last)"
        )
    daily = {method: [] for method in methods}
    for sid in history.series_ids:
        stock = facts.loc[facts.series_id.eq(sid)].copy()
        returns = (
            stock[keys + ["stock_excess", "market_excess"]]
            .rename(columns={"market_excess": "hedge_excess"})
            .assign(
                hedge_id=history.market_id,
                source_id=source_id,
                stock_tradable=stock.stock_can_trade.astype(bool).to_numpy(),
                hedge_tradable=stock.market_can_trade.astype(bool).to_numpy(),
                stock_exit=stock.is_terminal.fillna(False).astype(bool).to_numpy(),
                settlement=False,
            )
        )
        for method, delivery in instructions.items():
            issued = delivery.loc[
                delivery.series_id.eq(sid)
                & delivery.signal_session.isin(planned_signals)
            ].copy()
            daily[method].append(
                replay_returns(
                    clock,
                    returns,
                    issued,
                    series_id=sid,
                    hedge_id=history.market_id,
                    strategy_id=f"{method}/band-0",
                    policy=policy,
                    first_session=first,
                    last_session=last,
                    liquidation_session=last,
                    expected_signals=planned_signals,
                    observation_source_id=source_id,
                    method_id=method,
                )
            )
    daily = {
        method: pd.concat(frames, ignore_index=True) for method, frames in daily.items()
    }
    score_grid = expected_sessions(
        clock, history.series_ids, first=score_first, last=score_last
    ).assign(source_id=source_id)
    scored_daily = {
        method: frame.loc[frame.session.between(score_first, score_last)].copy()
        for method, frame in daily.items()
    }
    replay = evaluate_replays(
        score_grid,
        scored_daily,
        allowed_exclusions={"no_opening_exposure", "missing_return"},
        tail_probability=0.05,
    )

    event_search = expected_sessions(
        clock, history.series_ids, first=events_first, last=events_last
    ).assign(source_id=source_id)
    features = feature_frame.copy()
    if "source_id" in features.attrs and features.attrs["source_id"] != source_id:
        raise ValueError("Event features use another source")
    if "clock_id" in features.attrs and features.attrs["clock_id"] != clock.clock_id:
        raise ValueError("Event features use another clock")
    features.attrs.update(source_id=source_id, clock_id=clock.clock_id)
    events = select_events(
        event_search,
        features,
        calendar=clock,
        cooldown_sessions=0,
        cooldown_scope="per_stock",
    )
    outcomes = facts[keys + ["stock_excess", "market_excess"]].assign(
        clock_id=clock.clock_id, source_id=source_id
    )
    tradable = facts.stock_can_trade & facts.market_can_trade
    outcomes["status"] = np.select(
        [~facts.paired_return_available, ~selection.mask(facts), ~tradable],
        ["missing_pair", "excluded_pair", "nontradable_window"],
        default="available",
    )
    outcomes.loc[facts.is_terminal.fillna(False).to_numpy(), "status"] = (
        "terminal_window"
    )
    trade_index = pd.MultiIndex.from_frame(facts[keys])
    executable = pd.Series(tradable.to_numpy(dtype=bool), index=trade_index)
    revision_rows = {}
    for method, forecast in predictions.forecasts.items():
        revisions = revision_targets(forecast, limits=policy.limits)
        execution_dates = revisions.signal_session.map(
            lambda date: clock.shift(date, 1)
        )
        execution_keys = pd.MultiIndex.from_arrays(
            [revisions.series_id, execution_dates], names=keys
        )
        can_execute = executable.reindex(execution_keys).eq(True).to_numpy(dtype=bool)
        revisions.loc[revisions.status.eq("available") & ~can_execute, "status"] = (
            "nontradable_execution"
        )
        revision_rows[method] = score_revisions(
            events,
            revisions,
            outcomes,
            calendar=clock,
            horizons=(1,),
            split_end=score_last,
            window_admission="common_longest",
        )
    event_evaluation = paired_event_losses(
        expected_event_keys(events, (1,)),
        revision_rows,
        allowed_exclusions={
            "missing_reference",
            "missing_prior_forecast",
            "missing_features",
            "missing_expert",
            "zero_adjusted_mass",
            "outside_clock",
            "outside_window",
            "missing_pair",
            "excluded_pair",
            "nontradable_window",
            "terminal_window",
            "nontradable_execution",
        },
        weighting="equal_date",
    )
    return {
        "replays": daily,
        "instruction_audit": instruction_audit,
        "replay_coverage": replay.coverage,
        "replay_paired": replay.paired,
        "replay_daily": replay.daily,
        "replay_summary": replay.summary,
        "events": events,
        "revision_rows": revision_rows,
        "event_coverage": event_evaluation.coverage,
        "event_paired": event_evaluation.paired,
        "event_summary": event_evaluation.summary,
        "event_units": revision_loss_units(
            event_evaluation.paired,
            ["hedged_mse", "hold_mse", "loss_difference"],
            weighting="equal_date",
        ),
    }


def _summary_methods(frame):
    """Accept the named method index emitted by existing evaluation summaries."""
    result = frame.copy()
    named_index = [name for name in result.index.names if name is not None]
    if named_index and any(name not in result.columns for name in named_index):
        result = result.reset_index()
    if "method" not in result and "method_id" in result:
        result = result.rename(columns={"method_id": "method"})
    if not result.columns.is_unique or "method" not in result:
        raise ValueError("Summary inputs need uniquely named columns and a method")
    return result


def _paired_summary_wide(rows, keys, metric):
    """Require all declared deliveries; expose numerical exclusions separately."""
    methods = (MIXTURE_METHOD, DIRECT_METHOD, EW_METHOD)
    required = [*keys, "method", metric]
    if (
        not set(required).issubset(rows)
        or rows[required[:-1]].isna().any().any()
        or rows.duplicated([*keys, "method"]).any()
        or set(rows.method) != set(methods)
    ):
        raise ValueError("Expected unique complete summary keys for all three methods")
    if not rows.groupby(keys, observed=True, sort=False).size().eq(3).all():
        raise ValueError("A declared summary unit is missing a method delivery")
    values = rows[metric].to_numpy(dtype=float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError("Squared-loss summaries must be nonnegative or explicitly NaN")
    return rows.pivot(index=keys, columns="method", values=metric).reindex(
        columns=methods
    )


def summarize_development(
    beta_rows,
    simulation_replays,
    real_daily,
    *,
    calendar,
    first,
    last,
    uncertainty,
    simulation_events=None,
    real_events=None,
):
    """Summarize frozen development results with paired existing CI operators.

    This function accepts result tables and performs no input reads or writes.
    Simulation losses average families on common support across all methods;
    complete innovation groups are resampled. Real losses first average paired
    stocks within dates in the supplied replay_daily, then weight dates equally.
    Calendar blocks preserve all dates, including dates without usable pairs.
    Differences are candidate minus comparator, so negative favors candidate.
    Intervals condition on the fitted models, simulator law and market design.
    """
    from dataclasses import asdict

    from hedging.evaluation import calendar_block_interval, family_interval

    methods = (MIXTURE_METHOD, DIRECT_METHOD, EW_METHOD)
    comparisons = (
        (MIXTURE_METHOD, EW_METHOD),
        (DIRECT_METHOD, EW_METHOD),
        (MIXTURE_METHOD, DIRECT_METHOD),
    )
    random_settings = {key: uncertainty[key] for key in ("draws", "confidence", "seed")}
    draws, confidence = random_settings["draws"], random_settings["confidence"]
    means, intervals, coverage = [], [], []

    def unavailable_interval(estimate, reason):
        return {
            "estimate": estimate,
            "lower": np.nan,
            "upper": np.nan,
            "confidence": confidence,
            "draws": draws,
            "finite_draws": 0,
            "status": reason,
        }

    beta = _summary_methods(beta_rows)
    replay = _summary_methods(simulation_replays)
    if "horizon" not in beta or set(beta.horizon) != {2, 3}:
        raise ValueError("Report both approved beta forecast horizons, 2 and 3")
    for frame in (beta, replay):
        if not {"family_id", "innovation_group_id"}.issubset(frame):
            raise ValueError("Simulation summaries need family and innovation group")
        if not frame.groupby("family_id").innovation_group_id.nunique().eq(1).all():
            raise ValueError("A family cannot change its independent innovation group")
    if set(beta.family_id) != set(replay.family_id):
        raise ValueError(
            "Beta and hedge summaries must retain the same planned families"
        )
    if any(
        set(beta.loc[beta.horizon.eq(horizon), "family_id"]) != set(replay.family_id)
        for horizon in (2, 3)
    ):
        raise ValueError("Every planned family needs both beta forecast horizons")
    groups = pd.concat(
        [frame[["family_id", "innovation_group_id"]] for frame in (beta, replay)]
    )
    if not groups.groupby("family_id").innovation_group_id.nunique().eq(1).all():
        raise ValueError("Beta and hedge summaries disagree on shared innovations")

    simulation_tables = [
        ("simulation_beta", horizon, "mse", beta.loc[beta.horizon.eq(horizon)])
        for horizon in (2, 3)
    ]
    simulation_tables.append(("simulation_hedge", 2, "gross_mse", replay))
    for domain, horizon, metric, rows in simulation_tables:
        keys = ["family_id", "innovation_group_id"]
        wide = _paired_summary_wide(rows, keys, metric)
        paired = wide.loc[wide.notna().all(axis=1)].reset_index()
        unit_count = len(paired)
        group_count = paired.innovation_group_id.nunique()
        context = {"domain": domain, "horizon": horizon, "metric": metric}
        coverage.append(
            {
                **context,
                "unit": "family",
                "planned_units": len(wide),
                "paired_units": unit_count,
                "excluded_units": len(wide) - unit_count,
                "independent_groups": group_count,
            }
        )
        for method in methods:
            means.append(
                {
                    **context,
                    "method": method,
                    "estimate": paired[method].mean(),
                    "weighting": "equal_family_on_common_support",
                    "paired_units": unit_count,
                }
            )
        for method, baseline in comparisons:
            sample = paired.assign(difference=paired[method] - paired[baseline])
            if group_count >= 2:
                result = asdict(
                    family_interval(
                        sample,
                        independent_group="innovation_group_id",
                        statistic=lambda data: data.difference.mean(),
                        **random_settings,
                    )
                )
                result["status"] = "available"
            else:
                result = unavailable_interval(
                    sample.difference.mean(), "fewer_than_two_independent_groups"
                )
            intervals.append(
                {
                    **context,
                    "method": method,
                    "baseline": baseline,
                    "paired_units": unit_count,
                    "independent_groups": group_count,
                    "resampling": "complete_innovation_groups",
                    "seed": random_settings["seed"],
                    **result,
                }
            )

    daily = _summary_methods(real_daily)
    real_wide = _paired_summary_wide(daily, ["session"], "gross_mse")
    if "paired_stocks" not in daily:
        raise ValueError("Real daily risk must retain its paired stock counts")
    counts = daily.paired_stocks.to_numpy(dtype=float)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
        or not daily.groupby("session").paired_stocks.nunique().eq(1).all()
        or not daily.gross_mse.notna().eq(daily.paired_stocks.gt(0)).all()
    ):
        raise ValueError("Real methods must share the same explicit paired stock-days")
    if "clock_id" in daily and not daily.clock_id.eq(calendar.clock_id).all():
        raise ValueError("Real daily summaries use another calendar")
    start, end = calendar.position(first), calendar.position(last)
    sessions = calendar.sessions[start : end + 1]
    if len(real_wide) != len(sessions) or not real_wide.index.isin(sessions).all():
        raise ValueError("Real inference must retain every declared market session")
    real_wide = real_wide.reindex(sessions).rename_axis("session").reset_index()
    usable = real_wide[list(methods)].notna().all(axis=1)
    context = {"domain": "real_hedge", "horizon": 2, "metric": "gross_mse"}
    coverage.append(
        {
            **context,
            "unit": "market_session",
            "planned_units": len(sessions),
            "paired_units": int(usable.sum()),
            "excluded_units": int((~usable).sum()),
            "independent_groups": np.nan,
        }
    )
    for method in methods:
        means.append(
            {
                **context,
                "method": method,
                "estimate": real_wide[method].mean(),
                "weighting": "equal_date_after_paired_stock_average",
                "paired_units": int(usable.sum()),
            }
        )
    for method, baseline in comparisons:
        sample = real_wide.assign(difference=real_wide[method] - real_wide[baseline])
        if usable.any():
            result = asdict(
                calendar_block_interval(
                    sample,
                    calendar=calendar,
                    first=first,
                    last=last,
                    statistic=lambda data: data.difference.mean(),
                    block_length=uncertainty["real_calendar_block_length"],
                    **random_settings,
                )
            )
            result["status"] = (
                "available"
                if result["finite_draws"] == draws
                else "undefined_bootstrap_draws"
            )
        else:
            result = unavailable_interval(np.nan, "no_paired_dates")
        intervals.append(
            {
                **context,
                "method": method,
                "baseline": baseline,
                "paired_units": int(usable.sum()),
                "independent_groups": np.nan,
                "resampling": "synchronized_market_session_blocks",
                "block_length": uncertainty["real_calendar_block_length"],
                "seed": random_settings["seed"],
                **result,
            }
        )
    tables = {
        "means": pd.DataFrame(means),
        "paired_intervals": pd.DataFrame(intervals),
        "coverage": pd.DataFrame(coverage),
    }
    # Keep event summaries at their existing weighting and coverage. Their
    # conditional event population differs from the continuous replay above.
    if simulation_events is not None:
        tables["simulation_event_summary"] = _summary_methods(simulation_events)
    if real_events is not None:
        tables["real_event_summary"] = _summary_methods(real_events)
    return tables
