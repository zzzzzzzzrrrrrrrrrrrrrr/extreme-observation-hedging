"""Evaluation calls for the current full-stack development experiment.

Imports do not read inputs or run research. Alarm calibration operates on final
probabilities and does not gate the daily hedge. Event scoring uses one realized
return interval (scoring_horizon=1), whereas model forecasts use horizons 2/3.
"""

import numpy as np
import pandas as pd

from hedging.evaluation import (
    evaluate_replays,
    expected_event_keys,
    expected_sessions,
    paired_event_losses,
    revision_loss_units,
    score_revisions,
    select_events,
)
from hedging.evaluation.alarms import alarm_summary
from hedging.evaluation.inference import summarize_development as summarize_results
from hedging.evaluation.probabilities import probability_diagnostics
from hedging.strategy import replay_returns, revision_targets

from fullstack_models import DIRECT_METHOD, EW_METHOD, MIXTURE_METHOD, make_instructions


__all__ = [
    "alarm_summary",
    "probability_diagnostics",
    "replay_and_revisions",
    "summarize_development",
]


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
    """Apply the declared development method comparisons to retained results."""
    return summarize_results(
        beta_rows,
        simulation_replays,
        real_daily,
        calendar=calendar,
        first=first,
        last=last,
        uncertainty=uncertainty,
        simulation_events=simulation_events,
        real_events=real_events,
        methods=(MIXTURE_METHOD, DIRECT_METHOD, EW_METHOD),
        comparisons=(
            (MIXTURE_METHOD, EW_METHOD),
            (DIRECT_METHOD, EW_METHOD),
            (MIXTURE_METHOD, DIRECT_METHOD),
        ),
    )
