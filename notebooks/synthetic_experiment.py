"""Public-API orchestration for the artificial replay notebook; no import-time work."""

from functools import partial

import numpy as np
import pandas as pd

from hedging.evaluation import (
    calendar_block_interval,
    evaluate_beta_forecasts,
    expected_event_keys,
    expected_sessions,
    paired_event_losses,
    score_revisions,
    select_events,
)
from hedging.features.methods.causal import build_features, build_lagged_market_feature
from hedging.models import Experiment
from hedging.models.combination import combine_forecasts
from hedging.models.methods.calibration import fit_temperature
from hedging.models.methods.reference_forecast import reference_forecasts
from hedging.models.methods.state import fit_classifier
from hedging.models.prior_adjustment import adjust_prior
from hedging.models.training import prepare_population
from hedging.reference.methods.ew import estimate_reference
from hedging.samples import SamplePlan, build_samples
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.gaussian import simulate_family
from hedging.strategy import hedge_instructions, replay_shares, revision_targets
from hedging.strategy.accounting import MarketClose, Quote


def estimate(history, *, settings, selection):
    sessions = history.calendar.sessions
    return estimate_reference(
        history,
        settings,
        start=sessions[0],
        end=sessions[-1],
        residual_selection=selection,
        update_selection=selection,
    )


def observable_features(history, *, estimate, settings):
    reference = estimate(history)
    base = build_features(reference, settings)
    lagged = build_lagged_market_feature(reference)
    return (
        base.merge(lagged, on=["series_id", "session"], validate="one_to_one")
        .sort_values(["series_id", "session"])
        .reset_index(drop=True)
    )


def training_design(
    calibration,
    scenario,
    roles,
    clock,
    *,
    seed,
    path_ids,
    feature_id,
    experiment_id,
    weighting_id,
):
    families = {
        output.family_id: output
        for output in run_monte_carlo(
            partial(simulate_family, calibration, scenario),
            [FamilyRequest(name, seed, path_ids) for name in roles],
        )
    }
    plan = SamplePlan(
        pd.concat([family.path_manifest for family in families.values()]),
        family_splits=roles,
        calendars=[clock],
    )
    sample = next(iter(families.values()))
    experiment = Experiment(
        experiment_id,
        plan.plan_id,
        sample.dgp_id,
        sample.dgp_version,
        feature_id,
        weighting_id,
    )
    return families, plan, experiment


def population(
    role,
    *,
    families,
    roles,
    observable_features,
    feature_id,
    clock,
    plan,
    experiment,
    feature_columns,
    windows,
    weights,
):
    first_signal, last_signal, last_target = windows
    batches = []
    for owner, generated in families.items():
        if roles[owner] != role:
            continue
        observable = generated.feature_artifact(
            observable_features, feature_spec_id=feature_id
        )
        batches.append(
            build_samples(
                observable,
                generated.truth,
                clock,
                reference=observable,
                plan=plan,
                path_ids=generated.path_manifest.series_id,
                feature_columns=feature_columns,
                first_signal=first_signal,
                last_signal=last_signal,
                last_target=last_target,
            )
        )
    return prepare_population(
        batches,
        plan=plan,
        experiment=experiment,
        role=role,
        windows=windows,
        weights=weights,
        feature_columns=feature_columns,
    )


def fit_state_model(
    algorithm,
    model_id,
    calibrator_id,
    *,
    train,
    calibration,
    predictors,
    plan,
    temperature_bounds,
    alignment,
):
    fitted = fit_classifier(
        train, algorithm=algorithm, predictors=predictors, model_id=model_id
    )
    calibrator = fit_temperature(
        calibration,
        [fitted.predict(signals) for signals in calibration.signals()],
        training=train,
        training_rows=fitted.admitted,
        plan=plan,
        calibrator_id=calibrator_id,
        temperature_bounds=temperature_bounds,
        alignment=alignment,
    )
    return fitted, calibrator


def mixture_prediction(
    name, observable_signals, *, state_models, experts, target_prior, target_prior_id
):
    fitted, calibrator = state_models[name]
    adjusted = adjust_prior(
        calibrator.apply(fitted.predict(observable_signals)),
        target_prior=target_prior,
        target_prior_id=target_prior_id,
    )
    return combine_forecasts(
        adjusted, experts.predict(observable_signals), method_id=f"toy-{name}"
    )


def mixture_forecasts(signals, *, state_models, experts, target_prior, target_prior_id):
    return {
        name: mixture_prediction(
            name,
            signals,
            state_models=state_models,
            experts=experts,
            target_prior=target_prior,
            target_prior_id=target_prior_id,
        )
        for name in state_models
    }


def compare_beta(
    comparison,
    plan,
    families,
    *,
    state_models,
    methods,
    mixture_prediction,
    direct,
    estimate,
    clock,
    target_prior,
    reference_spec_id,
    allowed_exclusions,
    allowed_truth_exclusions,
):
    expected = comparison.evaluation_targets(plan)
    prediction_rows = {name: [] for name in methods}
    observed_families = {family.generation_id: family for family in families.values()}
    for observed_signals in comparison.signals():
        for name in state_models:
            prediction_rows[name].append(
                mixture_prediction(name, observed_signals).evaluation_rows()
            )
        prediction_rows["direct"].append(
            direct.predict(observed_signals).evaluation_rows()
        )
        history = observed_families[observed_signals.source_id].history
        baseline = reference_forecasts(
            estimate(history),
            calendar=clock,
            source_id=observed_signals.source_id,
            reference_spec_id=reference_spec_id,
            method_id="toy-reference",
            signal_keys=observed_signals.rows[["series_id", "session"]],
        )
        prediction_rows["reference"].append(
            comparison.reference_evaluation_rows(baseline)
        )
    result = evaluate_beta_forecasts(
        expected,
        {
            name: pd.concat(parts, ignore_index=True)
            for name, parts in prediction_rows.items()
        },
        calendar=clock,
        role=comparison.role,
        target_prior=target_prior,
        allowed_exclusions=allowed_exclusions,
        allowed_truth_exclusions=allowed_truth_exclusions,
    )
    return expected, result


def compare_revisions(
    clock,
    stock_id,
    source,
    features,
    observed,
    forecasts,
    *,
    horizons,
    limits,
    cooldown_sessions,
    cooldown_scope,
    window_admission,
    weighting,
    allowed_exclusions,
):
    dates = clock.sessions
    grid = expected_sessions(clock, [stock_id], first=dates[0], last=dates[-1]).assign(
        source_id=source
    )
    features.attrs.update(clock_id=clock.clock_id, source_id=source)
    events = select_events(
        grid,
        features,
        calendar=clock,
        cooldown_sessions=cooldown_sessions,
        cooldown_scope=cooldown_scope,
    )
    event_grid = expected_event_keys(events, horizons)
    outcomes = (
        observed.at_session_closes()[
            [
                "series_id",
                "session",
                "stock_excess",
                "market_excess",
                "paired_return_available",
            ]
        ]
        .copy()
        .assign(clock_id=clock.clock_id, source_id=source)
    )
    outcomes["status"] = np.where(
        outcomes.paired_return_available, "available", "missing_pair"
    )
    rows = {
        name: score_revisions(
            events,
            revision_targets(forecast, limits=limits),
            outcomes,
            calendar=clock,
            horizons=horizons,
            split_end=dates[-1],
            window_admission=window_admission,
        )
        for name, forecast in forecasts.items()
    }
    return grid, paired_event_losses(
        event_grid, rows, allowed_exclusions=allowed_exclusions, weighting=weighting
    )


def replay_accounts(
    quotes,
    clock,
    forecasts,
    *,
    stock_id,
    hedge_id,
    source,
    policy,
    limits,
    bands,
    rates,
):
    tape = [
        MarketClose(
            dt,
            Quote(float(stock), float(stock), True),
            Quote(float(hedge), float(hedge), True),
            series_id=stock_id,
            hedge_id=hedge_id,
            source_id=source,
            **rates,
        )
        for dt, (stock, hedge) in quotes.iterrows()
    ]
    daily = {}
    for name, forecast in forecasts.items():
        for band in bands:
            strategy = f"{name}-band-{band}"
            instructions = hedge_instructions(
                forecast,
                strategy_id=strategy,
                hedge_id=hedge_id,
                limits=limits,
                band=band,
            )
            daily[strategy] = replay_shares(
                clock,
                tape,
                instructions,
                series_id=stock_id,
                hedge_id=hedge_id,
                strategy_id=strategy,
                policy=policy,
                liquidation_session=clock.sessions[-1],
            )
    return daily


def paired_interval(daily, clock, *, methods, block_length, draws, confidence, seed):
    dates = clock.sessions
    wide = daily.pivot(index="session", columns="method", values="gross_mse").reindex(
        dates
    )
    wide.index.name = "session"
    left, right = methods
    return calendar_block_interval(
        wide.reset_index(),
        calendar=clock,
        first=dates[0],
        last=dates[-1],
        statistic=lambda values: (values[left] - values[right]).mean(),
        block_length=block_length,
        draws=draws,
        confidence=confidence,
        seed=seed,
    )
