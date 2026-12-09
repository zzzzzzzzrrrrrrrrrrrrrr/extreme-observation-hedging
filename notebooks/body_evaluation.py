"""Cross-environment calls for the fixed versus empirical-body experiment.

All fitting stays in the existing model helpers. Evaluation preserves the
observed DGP/source, names an explicit transfer protocol, and keeps training and
evaluation plans separate. Imports perform no reads, fits or research runs.
"""

from dataclasses import replace
from pathlib import Path
import pickle

import pandas as pd

from hedging.domain import PairSelection
from hedging.evaluation import (
    evaluate_beta_forecasts,
    evaluate_replays,
    expected_event_keys,
    expected_sessions,
    paired_event_losses,
    revision_loss_units,
)
from hedging.evaluation.alarms import calibrate_alarm, paired_alarm_summary
from hedging.evaluation.inference import (
    summarize_real_comparison,
    summarize_simulation_comparison,
)
from hedging.evaluation.probabilities import probability_diagnostics
from hedging.models.methods.reference_forecast import reference_forecasts
from hedging.models.prior_adjustment import adjust_prior

from fullstack_evaluation import replay_and_revisions
from fullstack_experiment import family_inference_signals, write_json
from fullstack_models import (
    DIRECT_METHOD,
    EW_METHOD,
    MIXTURE_METHOD,
    TARGET_PRIOR_ID,
    predict_models,
)


ENVIRONMENTS = ("A", "H")
METHODS = ("A::mixture", "A::direct", "H::mixture", "H::direct", "EW")
CONTRASTS = (
    ("H::mixture", "A::mixture"),
    ("H::direct", "A::direct"),
    ("A::mixture", "A::direct"),
    ("H::mixture", "H::direct"),
    ("A::mixture", "EW"),
    ("A::direct", "EW"),
    ("H::mixture", "EW"),
    ("H::direct", "EW"),
)
BETA_EXCLUSIONS = {
    "missing_features",
    "missing_reference",
    "missing_expert",
    "zero_adjusted_mass",
}
EVENT_EXCLUSIONS = BETA_EXCLUSIONS | {
    "missing_prior_forecast",
    "outside_clock",
    "outside_window",
    "missing_pair",
    "excluded_pair",
    "nontradable_window",
    "terminal_window",
    "nontradable_execution",
}


def comparison_method(training_environment, method_id):
    if training_environment not in ENVIRONMENTS:
        raise ValueError("Declare A or H as the training environment")
    if method_id == EW_METHOD:
        return "EW"
    names = {MIXTURE_METHOD: "mixture", DIRECT_METHOD: "direct"}
    return f"{training_environment}::{names[method_id]}"


def _plain(frame):
    if any(name is not None for name in frame.index.names):
        frame = frame.reset_index()
    frame = frame.copy()
    frame.attrs = {}
    return frame


def _same_rows(left, right, keys):
    """Compare complete records, including statuses and economic provenance."""
    pd.testing.assert_frame_equal(
        left.sort_values(keys).reset_index(drop=True),
        right.sort_values(keys).reset_index(drop=True),
        check_exact=True,
    )


def _combine_methods(by_training, *, keys):
    if set(by_training) != set(ENVIRONMENTS):
        raise ValueError("Both frozen training environments are required")
    _same_rows(by_training["A"][EW_METHOD], by_training["H"][EW_METHOD], keys)
    return {
        comparison_method(training, method): frame
        for training in ENVIRONMENTS
        for method, frame in by_training[training].items()
        if method != EW_METHOD or training == "A"
    }


def _probability_rows(probabilities, item):
    request, family = item["request"], item["family"]
    rows = probabilities.rows.loc[
        probabilities.rows.signal_session.between(
            request["first_signal"], request["last_signal"]
        )
    ].copy()
    if not rows.status.eq("available").all():
        raise ValueError(
            "Every declared alarm signal needs available final probabilities"
        )
    rows = rows.merge(
        family.path_manifest[
            ["series_id", "family_id", "mechanism", "innovation_group_id"]
        ],
        on="series_id",
        validate="many_to_one",
    )
    clock = family.history.calendar
    rows["offset"] = rows.signal_session.map(clock.position) - clock.position(
        request["first_signal"]
    )
    return rows.assign(
        source_id=family.generation_id,
        clock_id=clock.clock_id,
        observed_dgp_id=probabilities.signals.rows.attrs["dgp_id"],
        observed_dgp_version=probabilities.signals.rows.attrs["dgp_version"],
        training_plan_id=probabilities.experiment.plan_id,
        training_dgp_id=probabilities.experiment.dgp_id,
        training_dgp_version=probabilities.experiment.dgp_version,
        model_id=probabilities.model_id,
    )


def calibrate_home_alarm(
    environment_output, receipts, fits, protocol, *, training_environment
):
    """Freeze a cutoff using only this fit's own retained tuning families."""
    if training_environment not in ENVIRONMENTS:
        raise ValueError("Name the calibration's home training environment")
    if dict(fits.direct.target_prior) != dict(protocol["target_prior"]):
        raise ValueError("Home alarm and forecast priors must be the same frozen prior")
    requests = receipts.loc[receipts.status.eq("retained") & receipts.role.eq("tuning")]
    if requests.empty or requests.family_id.duplicated().any():
        raise ValueError("Declare unique home tuning families")
    rows = []
    for request in requests.to_dict("records"):
        with (
            Path(environment_output) / "families" / (request["family_id"] + ".pkl")
        ).open("rb") as stream:
            item = pickle.load(stream)
        if (
            item["request"]["role"] != "tuning"
            or item["request"]["family_id"] != request["family_id"]
        ):
            raise ValueError("Calibration source differs from the home tuning receipt")
        signals = family_inference_signals(item)
        # No transfer declaration is supplied here: a foreign calibration DGP
        # must fail the fitted model's existing prediction contract.
        raw = fits.classifier.predict(signals)
        calibrated = fits.calibrator.apply(raw)
        adjusted = adjust_prior(
            calibrated,
            target_prior=protocol["target_prior"],
            target_prior_id=TARGET_PRIOR_ID,
        )
        rows.append(_probability_rows(adjusted, item))
    frame = pd.concat(rows, ignore_index=True)
    provenance = {
        "training_plan_id": fits.classifier.experiment.plan_id,
        "training_dgp_id": fits.classifier.experiment.dgp_id,
        "training_dgp_version": fits.classifier.experiment.dgp_version,
        "classifier_model_id": fits.classifier.model_id,
        "training_population_id": fits.classifier.training_population_id,
        "calibrator_id": fits.calibrator.calibrator_id,
        "temperature": fits.calibrator.temperature,
        "temperature_population_id": fits.calibrator.calibration_population_id,
        "target_prior": dict(protocol["target_prior"]),
    }
    return calibrate_alarm(
        frame, training_environment=training_environment, provenance=provenance
    )


def evaluate_transfer_beta(expected, forecasts, *, calendar, target_prior):
    """Project only the evaluation-plan scope; preserve original deliveries.

    A forecast's plan_id names its frozen training experiment. The independently
    admitted expected table names the evaluation sample plan. Those identifiers
    need not coincide under transfer. All actual source/DGP/calendar/feature
    stamps and forecast target checks remain active in the public evaluator.
    """
    if (
        "plan_id" not in expected
        or expected.plan_id.isna().any()
        or expected.plan_id.nunique() != 1
    ):
        raise ValueError("Expected truth needs one verified evaluation sample plan")
    projection = expected.rename(columns={"plan_id": "evaluation_plan_id"}).copy()
    projection.attrs = dict(expected.attrs)
    projection.attrs.pop("plan_id", None)
    return evaluate_beta_forecasts(
        projection,
        forecasts,
        calendar=calendar,
        role="final_evaluation",
        target_prior=target_prior,
        allowed_exclusions=BETA_EXCLUSIONS,
    )


def _common_replay_events(by_training, *, calendar, series_ids, source_id, first, last):
    """Re-evaluate the existing ledgers and event rows on joint five-method support."""
    replays = _combine_methods(
        {training: result["replays"] for training, result in by_training.items()},
        keys=["series_id", "session"],
    )
    expected = expected_sessions(calendar, series_ids, first=first, last=last).assign(
        source_id=source_id
    )
    risk = evaluate_replays(
        expected,
        {
            method: frame.loc[frame.session.between(first, last)].copy()
            for method, frame in replays.items()
        },
        allowed_exclusions={"no_opening_exposure", "missing_return"},
        tail_probability=0.05,
    )
    _same_rows(
        by_training["A"]["events"],
        by_training["H"]["events"],
        ["series_id", "signal_session"],
    )
    events = by_training["A"]["events"]
    revisions = _combine_methods(
        {training: result["revision_rows"] for training, result in by_training.items()},
        keys=["series_id", "signal_session", "scoring_horizon"],
    )
    event = paired_event_losses(
        expected_event_keys(events, (1,)),
        revisions,
        allowed_exclusions=EVENT_EXCLUSIONS,
        weighting="equal_date",
    )
    return {
        "replay-summary": _plain(risk.summary),
        "replay-coverage": risk.coverage,
        "replay-paired": risk.paired,
        "replay-daily": risk.daily,
        "events": events,
        "event-summary": _plain(event.summary),
        "event-coverage": event.coverage,
        "event-paired": event.paired,
        "event-units": revision_loss_units(
            event.paired,
            ["hedged_mse", "hold_mse", "loss_difference"],
            weighting="equal_date",
        ),
    }


def _fallback_summary(audit):
    keys = ["training_environment", "method_id"]
    return audit.groupby(keys, as_index=False).agg(
        instruction_rows=("used_fallback", "size"),
        fallback_rows=("used_fallback", "sum"),
    )


def _write_tables(output, tables, summaries, audit):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        _plain(frame).to_parquet(output / (name + ".parquet"), index=False)
    for name, frame in summaries.items():
        _plain(frame).to_csv(output / (name + ".csv"), index=False)
    write_json(output / "evaluation-audit.json", audit)


def evaluate_cross_environment(
    environment_output,
    receipts,
    populations,
    plan,
    fits_by_training,
    home_alarm_calibrations,
    protocol,
    policy,
    output,
    *,
    environment_id,
):
    """Evaluate both frozen fits on one actual environment and common keys.

    Only final_evaluation families are read here. The home tuning deliveries are
    supplied by calibrate_home_alarm; no target-domain tuning file is opened.
    """
    if environment_id not in ENVIRONMENTS or set(fits_by_training) != set(ENVIRONMENTS):
        raise ValueError("Declare one evaluation domain and both frozen training fits")
    if set(home_alarm_calibrations) != set(ENVIRONMENTS):
        raise ValueError("Supply each frozen fit's own home alarm calibration")
    for training, fits in fits_by_training.items():
        binding = home_alarm_calibrations[training]["audit"]
        expected_binding = {
            "training_environment": training,
            "threshold_environment": training,
            "training_plan_id": fits.classifier.experiment.plan_id,
            "training_dgp_id": fits.classifier.experiment.dgp_id,
            "training_dgp_version": fits.classifier.experiment.dgp_version,
            "classifier_model_id": fits.classifier.model_id,
            "training_population_id": fits.classifier.training_population_id,
            "calibrator_id": fits.calibrator.calibrator_id,
            "temperature": fits.calibrator.temperature,
            "temperature_population_id": fits.calibrator.calibration_population_id,
            "target_prior": dict(fits.direct.target_prior),
        }
        if any(binding.get(key) != value for key, value in expected_binding.items()):
            raise ValueError(
                "Home alarm calibration belongs to another frozen fit or prior"
            )
        if dict(fits.direct.target_prior) != dict(protocol["target_prior"]):
            raise ValueError("Cross evaluation cannot replace the frozen target prior")
    population = populations["final_evaluation"]
    population.require_role("final_evaluation")
    expected = population.evaluation_targets(plan)
    expected_by_family = dict(tuple(expected.groupby("family_id", sort=False)))
    retained = receipts.loc[
        receipts.status.eq("retained") & receipts.role.eq("final_evaluation")
    ]
    if retained.family_id.duplicated().any() or set(retained.family_id) != set(
        expected_by_family
    ):
        raise ValueError(
            "Retained assessment receipts differ from the independently admitted grid"
        )
    names = (
        "probability-raw",
        "probability-calibrated",
        "probability-adjusted",
        "beta-summary",
        "beta-coverage",
        "beta-paired",
        "forecasts",
        "transfer-audit",
        "replay-summary",
        "replay-coverage",
        "replay-daily",
        "events",
        "event-summary",
        "event-coverage",
        "event-paired",
        "instruction-audit",
    )
    collected = {name: [] for name in names}
    selection = PairSelection(
        stock_terminal=True,
        stock_unknown=True,
        market_terminal=True,
        market_unknown=True,
    )
    for number, request in enumerate(retained.to_dict("records")):
        with (
            Path(environment_output) / "families" / (request["family_id"] + ".pkl")
        ).open("rb") as stream:
            item = pickle.load(stream)
        if (
            item["request"]["role"] != "final_evaluation"
            or item["request"]["family_id"] != request["family_id"]
        ):
            raise ValueError("Evaluation family differs from the assessment receipt")
        family, clock = item["family"], item["family"].history.calendar
        original_signals = family_inference_signals(item)
        identity = dict(
            family_id=request["family_id"],
            innovation_group_id=family.path_manifest.innovation_group_id.iloc[0],
            evaluation_environment=environment_id,
        )
        forecasts, replays = {}, {}
        warmup = protocol["path"]["warmup"]
        last_signal = clock.position(request["last_signal"])
        score_first, score_last = (
            clock.sessions[warmup + 2],
            clock.sessions[last_signal + 2],
        )
        facts = family.history.at_session_closes()[["series_id", "session"]].assign(
            stock_can_trade=True, market_can_trade=True
        )
        for training in ENVIRONMENTS:
            fits = fits_by_training[training]
            transfer_id = (
                f"{protocol['experiment_id']}/transfer/{training}-to-{environment_id}"
            )
            signals = replace(original_signals, transfer_id=transfer_id)
            predictions = predict_models(
                fits,
                signals,
                item["reference"],
                reference_spec_id="ew63-cumulative60/v1",
            )
            for stage, probabilities in (
                ("raw", predictions.raw_probabilities),
                ("calibrated", predictions.calibrated_probabilities),
                ("adjusted", predictions.adjusted_probabilities),
            ):
                collected["probability-" + stage].append(
                    _probability_rows(probabilities, item).assign(
                        training_environment=training,
                        evaluation_environment=environment_id,
                    )
                )
            delivered = {}
            for method, forecast in predictions.forecasts.items():
                full_rows = forecast.evaluation_rows()
                collected["forecasts"].append(
                    full_rows.assign(
                        training_environment=training,
                        comparison_method=comparison_method(training, method),
                        evaluation_plan_id=plan.plan_id,
                        transfer_id=transfer_id,
                        **identity,
                    )
                )
                if method == EW_METHOD:
                    signal_keys = signals.rows.loc[
                        signals.rows.session.between(
                            request["first_signal"], request["last_signal"]
                        ),
                        ["series_id", "session"],
                    ]
                    score_forecast = reference_forecasts(
                        item["reference"],
                        calendar=clock,
                        source_id=family.generation_id,
                        reference_spec_id="ew63-cumulative60/v1",
                        method_id=EW_METHOD,
                        signal_keys=signal_keys,
                    )
                    rows = population.reference_evaluation_rows(score_forecast)
                else:
                    rows = full_rows.loc[
                        full_rows.signal_session.between(
                            request["first_signal"], request["last_signal"]
                        )
                    ].copy()
                delivered[method] = rows
            forecasts[training] = delivered
            collected["transfer-audit"].append(
                pd.DataFrame(
                    [
                        {
                            **identity,
                            "training_environment": training,
                            "transfer_id": transfer_id,
                            "training_plan_id": fits.classifier.experiment.plan_id,
                            "training_dgp_id": fits.classifier.experiment.dgp_id,
                            "training_dgp_version": fits.classifier.experiment.dgp_version,
                            "evaluation_plan_id": plan.plan_id,
                            "observed_dgp_id": signals.rows.attrs["dgp_id"],
                            "observed_dgp_version": signals.rows.attrs["dgp_version"],
                            "source_id": signals.source_id,
                            "clock_id": clock.clock_id,
                            "temperature": fits.calibrator.temperature,
                            "temperature_population_id": fits.calibrator.calibration_population_id,
                            "threshold_environment": home_alarm_calibrations[training][
                                "audit"
                            ]["threshold_environment"],
                            "threshold": home_alarm_calibrations[training]["threshold"],
                        }
                    ]
                )
            )
            replays[training] = replay_and_revisions(
                family.history,
                item["reference"],
                item["features"],
                predictions,
                policy=policy,
                first=clock.sessions[warmup - 2],
                last=score_last,
                score_first=score_first,
                score_last=score_last,
                events_first=request["first_signal"],
                events_last=request["last_signal"],
                selection=selection,
                source_id=family.generation_id,
                execution_facts=facts,
                expected_signals=clock.sessions[warmup - 1 : last_signal + 1],
            )
            collected["instruction-audit"].append(
                replays[training]["instruction_audit"].assign(
                    training_environment=training, **identity
                )
            )
        matched = _combine_methods(
            forecasts, keys=["series_id", "signal_session", "horizon"]
        )
        beta = evaluate_transfer_beta(
            expected_by_family[request["family_id"]],
            matched,
            calendar=clock,
            target_prior=protocol["target_prior"],
        )
        for name in ("summary", "coverage", "paired"):
            collected["beta-" + name].append(getattr(beta, name).assign(**identity))
        common = _common_replay_events(
            replays,
            calendar=clock,
            series_ids=family.history.series_ids,
            source_id=family.generation_id,
            first=score_first,
            last=score_last,
        )
        for name in (
            "replay-summary",
            "replay-coverage",
            "replay-daily",
            "events",
            "event-summary",
            "event-coverage",
            "event-paired",
        ):
            collected[name].append(common[name].assign(**identity))
        if (number + 1) % 25 == 0:
            print(
                f"Evaluated {number + 1}/{len(retained)} matched families in environment {environment_id}",
                flush=True,
            )
    tables = {
        name: pd.concat(frames, ignore_index=True) for name, frames in collected.items()
    }
    # Preserve the original evaluation-plan truth independently of the scoring projection.
    tables["expected-beta"] = expected
    tables["home-alarm-calibration"] = pd.concat(
        [
            home_alarm_calibrations[training]["rows"].assign(
                training_environment=training
            )
            for training in ENVIRONMENTS
        ],
        ignore_index=True,
    )
    alarm = paired_alarm_summary(
        home_alarm_calibrations,
        {
            training: tables["probability-adjusted"].loc[
                tables["probability-adjusted"].training_environment.eq(training)
            ]
            for training in ENVIRONMENTS
        },
        **{key: protocol["inference"][key] for key in ("draws", "confidence", "seed")},
    )
    tables["alarm-per-family"] = alarm["per_family"].assign(
        evaluation_environment=environment_id
    )
    probabilities = []
    for training in ENVIRONMENTS:
        raw = tables["probability-raw"].loc[
            tables["probability-raw"].training_environment.eq(training)
        ]
        calibrated = tables["probability-calibrated"].loc[
            tables["probability-calibrated"].training_environment.eq(training)
        ]
        scored = probability_diagnostics(
            raw,
            calibrated,
            raw[["family_id", "mechanism", "offset"]],
            keys=["family_id", "mechanism", "offset"],
        )
        probabilities.append(
            scored["summary"].assign(
                training_environment=training, evaluation_environment=environment_id
            )
        )
    means, intervals = summarize_simulation_comparison(
        tables["beta-summary"],
        tables["replay-summary"],
        inference=protocol["inference"],
        environment_id=environment_id,
        methods=METHODS,
        comparisons=CONTRASTS,
    )
    summaries = {
        "means": means,
        "paired-intervals": intervals,
        "alarm-intervals": alarm["intervals"].assign(
            evaluation_environment=environment_id
        ),
        "probability-summary": pd.concat(probabilities, ignore_index=True),
        "fallback-summary": _fallback_summary(tables["instruction-audit"]),
        "turnover-summary": tables["replay-summary"]
        .groupby("method", as_index=False)
        .agg(
            families=("family_id", "size"),
            mean_family_hedge_turnover_proxy=("hedge_turnover_proxy", "mean"),
            mean_family_unhedged_mse=("unhedged_mse", "mean"),
        ),
        "event-summary": tables["event-summary"]
        .groupby(["method", "scoring_horizon"], as_index=False)
        .agg(
            families=("family_id", "size"),
            paired_event_families=("hedged_mse", "count"),
            paired_events=("paired_events", "sum"),
            mean_nonempty_family_hedged_mse=("hedged_mse", "mean"),
            mean_nonempty_family_hold_mse=("hold_mse", "mean"),
            mean_nonempty_family_loss_difference=("loss_difference", "mean"),
        ),
    }
    audit = {
        "evaluation_environment": environment_id,
        "evaluation_plan_id": plan.plan_id,
        "families": len(retained),
        "comparison_methods": list(METHODS),
        "home_alarm_calibrations": {
            training: frozen["audit"]
            for training, frozen in home_alarm_calibrations.items()
        },
        "threshold_rule": "Identical frozen home cutoff in both evaluation domains; paired home-only bootstrap for threshold uncertainty",
        "scoring_projection": "Original forecast training plan and original evaluation truth retained; scoring copy renames expected plan_id to evaluation_plan_id",
        "support": "Same actual evaluation source/calendar/targets; common five-method stock-day and beta support",
        "uncertainty": protocol["inference"],
        "interpretation": "Compare fits within each evaluation environment; own-environment success alone does not establish superiority",
    }
    _write_tables(output, tables, summaries, audit)
    return {
        **{key.replace("-", "_"): value for key, value in summaries.items()},
        "audit": audit,
    }


def pair_real_development(real_outputs, *, calendar, first, last, protocol, output):
    """Reconcile two NEW fixed-cohort real runs on identical actual stock-days.

    Call run_real_development for each frozen fit first. This function reads only
    those explicitly supplied result directories; it never accesses study data.
    Repeated EW ledgers/events must match exactly before retaining one control.
    """
    if set(real_outputs) != set(ENVIRONMENTS):
        raise ValueError("Supply the two new real-development output directories")
    runs, audits, ids, sources = {}, [], {}, {}
    expected_methods = {EW_METHOD, MIXTURE_METHOD, DIRECT_METHOD}
    for training in ENVIRONMENTS:
        directory = Path(real_outputs[training])
        ledgers = pd.read_parquet(directory / "replays.parquet")
        revisions = pd.read_parquet(directory / "revision-rows.parquet")
        events = pd.read_parquet(directory / "events.parquet")
        if set(ledgers.method_id) != expected_methods:
            raise ValueError("Real replay must retain the original three methods")
        if not revisions.empty and set(revisions.method_id) != expected_methods:
            raise ValueError(
                "Real event scoring must retain the original three methods"
            )
        if (
            ledgers.source_id.nunique() != 1
            or not ledgers.clock_id.eq(calendar.clock_id).all()
        ):
            raise ValueError(
                "Real outputs require one observation source on the declared calendar"
            )
        sources[training] = ledgers.source_id.iloc[0]
        ids[training] = set(ledgers.series_id)
        if len(ids[training]) != 500:
            raise ValueError("Retain the entire original fixed 500-stock cohort")
        event_rows = {}
        for method in expected_methods:
            frame = revisions.loc[revisions.method_id.eq(method)].copy()
            frame.attrs["method_id"] = method
            event_rows[method] = frame
        runs[training] = {
            "replays": {
                method: ledgers.loc[ledgers.method_id.eq(method)].copy()
                for method in expected_methods
            },
            "revision_rows": event_rows,
            "events": events,
        }
        audits.append(
            pd.read_parquet(directory / "instruction-audit.parquet").assign(
                training_environment=training
            )
        )
    if ids["A"] != ids["H"] or sources["A"] != sources["H"]:
        raise ValueError(
            "Real comparisons require identical cohort and observation source"
        )
    common = _common_replay_events(
        runs,
        calendar=calendar,
        series_ids=sorted(ids["A"]),
        source_id=sources["A"],
        first=first,
        last=last,
    )
    common["instruction-audit"] = pd.concat(audits, ignore_index=True)
    means, intervals = summarize_real_comparison(
        common["replay-daily"],
        calendar=calendar,
        first=first,
        last=last,
        inference=protocol["inference"],
        environment_id="real2011",
        methods=METHODS,
        comparisons=CONTRASTS,
    )
    summaries = {
        "means": means,
        "paired-intervals": intervals,
        "event-summary": common["event-summary"],
        "fallback-summary": _fallback_summary(common["instruction-audit"]),
        "replay-summary": common["replay-summary"],
    }
    audit = {
        "evaluation_environment": "real2011",
        "source_id": sources["A"],
        "clock_id": calendar.clock_id,
        "fixed_cohort_stocks": 500,
        "first": str(first),
        "last": str(last),
        "comparison_methods": list(METHODS),
        "ew_deliveries_exactly_equal": True,
        "support": "Public evaluator reconciles exact five-method stock/session keys before within-date averaging",
        "uncertainty": protocol["inference"],
        "interpretation": "Adaptive 2011 development evidence; idealized returns; no real mechanism labels or true beta",
    }
    _write_tables(output, common, summaries, audit)
    return {
        **{key.replace("-", "_"): value for key, value in summaries.items()},
        "audit": audit,
    }
