"""Shared experiment code for the empirical and reference-sensitivity account replays."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from statsmodels.regression.rolling import RollingOLS, RollingWLS

from hedging.evaluation import (
    evaluate_replays,
    expected_event_keys,
    expected_sessions,
    paired_event_losses,
    score_revisions,
    select_events,
)
from hedging.models import ReferenceInputs, Signals
from hedging.models.combination import combine_forecasts
from hedging.models.methods.reference_forecast import carry_forward_levels
from hedging.models.prior_adjustment import adjust_prior
from hedging.real_data.cohort_io import SPY_PERMNO
from hedging.strategy import hedge_instructions, replay_returns, revision_targets
from hedging.strategy.accounting import ReplayPolicy


def verify_study_inputs(study, expected_hashes):
    daily_files = ds.dataset(study / "daily", format="parquet").files
    filenames = {"manifest.json", "cohort.parquet", "factors.parquet"}
    filenames.update(Path(path).relative_to(study).as_posix() for path in daily_files)
    if filenames != set(expected_hashes):
        raise ValueError("Study input files differ from the calibration run")
    for filename, expected in expected_hashes.items():
        with (study / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(
                    f"Study input differs from the calibration run: {filename}"
                )


def previous_study_session(study, first):
    row = pd.read_parquet(
        study / "daily",
        columns=["dlyprevdt"],
        filters=[
            ("permno", "=", SPY_PERMNO),
            ("dlycaldt", "=", pd.Timestamp(first).date()),
        ],
    )
    return row.dlyprevdt.item()


def experiment_features(reference, settings, specification, fitted, build):
    """Build the real inputs under the development specification used for fitting."""
    feature_id = specification["feature_spec_id"]
    parameters = reference.specification.parameters
    rule = specification.get("rule")
    if (
        feature_id != fitted["feature_spec_id"]
        or asdict(settings) != specification["features"]
        or asdict(settings) != asdict(fitted["feature_settings"])
        or specification["reference"] != asdict(fitted["reference_settings"])
        or any(parameters.get(k) != v for k, v in specification["reference"].items())
        or reference.update_selection != fitted["selection"]
        or reference.residual_selection != fitted["selection"]
        or specification["update_selection"] != asdict(reference.update_selection)
        or rule != fitted["metadata"].get("rule")
        or (rule is None) != ("support_rule" not in parameters)
        or (
            rule is not None
            and (
                parameters["support_rule"] != "primary"
                or parameters["mass_threshold"] != rule["mass_threshold"]
                or parameters["effective_n_threshold"] != rule["effective_n_threshold"]
            )
        )
    ):
        raise ValueError(
            "Real feature settings disagree with the fitted feature specification"
        )
    frame = build(reference, settings)
    frame.attrs["feature_spec_id"] = feature_id
    return frame


def feature_identity(frame, fitted):
    feature_id = frame.attrs.get("feature_spec_id")
    if feature_id is None or feature_id != fitted["feature_spec_id"]:
        raise ValueError("The input feature version must match the fitted model")
    return feature_id


def reference_names(config):
    names = tuple(
        f"EW{config[key]['half_life']:g}" for key in ("reference", "slow_reference")
    )
    if names[0] == names[1]:
        raise ValueError("Select distinct reference and slow benchmark half-lives")
    return names


def require_account_reuse(
    identity,
    comparisons,
    fitted,
    baseline_manifest,
    hashes,
    baseline_config_sha,
):
    """Verify the frozen control and the companion fits before borrowing any account."""
    keys = (
        "max_probability_difference",
        "max_state_prediction_difference",
        "max_direct_prediction_difference",
    )
    metadata = fitted["metadata"]
    if (
        baseline_manifest["configuration_sha256"] != baseline_config_sha
        or baseline_manifest["model_sha256"] != hashes.get("old_model_sha256")
        or any(
            not hashes.get(key) or identity.get(key) != hashes[key]
            for key in ("old_model_sha256", "corrected_model_sha256")
        )
        or identity.get("numeric_training_and_probability_calibration_inputs_identical")
        is not True
        or identity.get("statuses_identical") is not True
        or metadata.get("fit_input_numeric_identity") is not True
        or metadata.get("public_identity_refit_only") is not True
        or any(
            type(row.get(k)) not in (int, float) or row[k] != 0
            for row in (identity, metadata)
            for k in keys
        )
        or comparisons.empty
        or set(comparisons.family_id) != set(fitted["temperature"].admitted.family_id)
        or comparisons.family_id.isna().any()
        or not comparisons.family_id.is_unique
        or not pd.api.types.is_bool_dtype(comparisons.statuses_identical)
        or not comparisons.statuses_identical.fillna(False).all()
        or not comparisons[list(keys)].eq(0).all(axis=None)
    ):
        raise ValueError(
            "Baseline account reuse requires evidence for equivalent fits and the same replay configuration"
        )


def account_analysis_hash(settings):
    """Bind cached accounts to the worker, its selected carry rule and the study settings."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(inspect.getsource(carry_forward_levels).encode())
    digest.update(json.dumps(settings, sort_keys=True).encode())
    return digest.hexdigest()


@contextmanager
def _atomic_output(destination):
    """Replace an output only after its writer has closed the complete file."""
    with TemporaryDirectory(dir=destination.parent) as directory:
        pending = Path(directory) / destination.name
        yield pending
        pending.replace(destination)


def _cached_account(checkpoint, fingerprint, account):
    try:
        data = checkpoint.read_bytes()
    except FileNotFoundError:
        return None
    # The trailer covers the entire published pickle, including validly encoded numbers.
    digest_size = hashlib.sha256().digest_size
    payload = memoryview(data)[:-digest_size]
    if hashlib.sha256(payload).digest() != data[-digest_size:]:
        return None
    saved = pickle.loads(payload)
    if saved["fingerprint"] != fingerprint:
        return None
    result = saved["result"]

    # The checkpoint is authoritative if a run stopped between publishing the two files.
    daily = result["daily"]
    try:
        matches = daily.equals(pd.read_parquet(account))
    except (OSError, ValueError):
        matches = False
    if not matches:
        with _atomic_output(account) as pending:
            daily.to_parquet(pending, index=False)
    return result


def publish_reference(
    frame, levels, method, calendar, *, source_id, spec_suffix, metadata
):
    inputs = ReferenceInputs(
        frame[["series_id", "session", "beta_before"]].assign(
            beta_after=np.asarray(levels)
        ),
        calendar,
        source_id,
        method + spec_suffix,
        market_id=SPY_PERMNO,
    )
    return carry_forward_levels(
        inputs,
        method_id=method,
        provenance={"forecast_rule": "carry_signal_close_estimate", **metadata},
    )


def research_stock(
    sid,
    frame,
    feature_frame,
    fitted_models,
    calendar,
    *,
    source_id,
    selection,
    config,
    output,
    checkpoint_inputs,
    reference_options,
):
    """Run both published validation analyses for one stock using the chosen reference metadata."""
    begin = time.monotonic()
    start = calendar.label(config["start"])
    end = calendar.label(config["end"])
    feature_id = feature_identity(feature_frame, fitted_models)
    primary, slow = reference_names(config)
    inputs = dict(
        feature_id=feature_id,
        experiment=config,
        source=source_id,
        clock=calendar.clock_id,
        selection=asdict(selection),
    )
    fingerprint = hashlib.sha256(
        json.dumps(inputs, sort_keys=True).encode()
        + checkpoint_inputs
        + pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
        + pd.util.hash_pandas_object(feature_frame, index=True).to_numpy().tobytes()
    ).hexdigest()
    checkpoint = output / "checkpoints" / f"{sid}.pkl"
    account = output / "accounts" / f"{sid}.parquet"
    saved = _cached_account(checkpoint, fingerprint, account)
    if saved is not None:
        return saved
    frame = frame.sort_values("session").reset_index(drop=True)
    feature_frame = feature_frame.sort_values("session").reset_index(drop=True)
    limits = tuple(config["limits"])
    window = config["rolling_window"]
    rolling_options = dict(
        window=window, min_nobs=config["rolling_min"], missing="drop"
    )
    admitted = selection.mask(frame)
    x = pd.DataFrame({"intercept": 1.0, "market": frame.market_excess.where(admitted)})
    y = frame.stock_excess.where(admitted)
    rolling = RollingOLS(y, x, **rolling_options).fit(params_only=True)
    u = feature_frame.standardized_residual.to_numpy(dtype=float, na_value=np.nan)
    robust_weights = np.minimum(
        1.0, config["huber_weight_cutoff"] / np.maximum(np.abs(u), 1e-12)
    )
    robust_weights = np.where(np.isfinite(robust_weights), robust_weights, 1.0)
    robust = RollingWLS(y, x, weights=robust_weights, **rolling_options).fit(
        params_only=True
    )
    frame["rolling_beta"] = rolling.params["market"].to_numpy()
    frame["robust_beta"] = robust.params["market"].to_numpy()
    # Two pre-validation closes supply prior forecasts without crossing outcome windows.
    signal_start = calendar.shift(start, -2)
    mask = frame.session.ge(signal_start)
    signal_frame = frame.loc[mask].reset_index(drop=True)
    z = feature_frame.loc[feature_frame.session.ge(signal_start)].reset_index(drop=True)
    forecasts = {
        name: publish_reference(
            signal_frame,
            signal_frame[column],
            name,
            calendar,
            source_id=source_id,
            **reference_options,
        )
        for name, column in [
            (primary, "beta_after"),
            (slow, "slow_beta"),
            (f"OLS{window}", "rolling_beta"),
            (f"RobustWLS{window}", "robust_beta"),
        ]
    }
    signals = Signals(
        z,
        calendar,
        source_id,
        feature_id,
        feature_columns=fitted_models["feature_columns"],
    )
    adjusted = adjust_prior(
        fitted_models["temperature"].apply(
            fitted_models["classifier"].predict(signals)
        ),
        target_prior=fitted_models["target_prior"],
        target_prior_id=fitted_models["target_prior_id"],
    )
    forecasts["State"] = combine_forecasts(
        adjusted, fitted_models["experts"].predict(signals), method_id="real-state-v1"
    )
    forecasts["Direct"] = fitted_models["direct"].predict(signals)
    validation = frame.loc[frame.session.between(start, end)].copy()
    returns = (
        validation[["series_id", "session", "stock_excess", "market_excess"]]
        .rename(columns={"market_excess": "hedge_excess"})
        .assign(
            hedge_id=SPY_PERMNO,
            source_id=source_id,
            stock_tradable=validation.stock_can_trade.fillna(False)
            .astype(bool)
            .to_numpy(),
            hedge_tradable=validation.market_can_trade.fillna(False)
            .astype(bool)
            .to_numpy(),
            stock_exit=validation.is_terminal.fillna(False).astype(bool).to_numpy(),
            settlement=False,
        )
    )
    policy = ReplayPolicy(
        1.0,
        1.0,
        limits,
        0.0,
        0.0,
        "first_tradable_close",
        initial_ratio=float(config["initial_ratio"]),
    )
    daily, revisions, instruction_diagnostics = {}, {}, []
    expected = expected_sessions(calendar, [sid], first=start, last=end).assign(
        source_id=source_id
    )
    event_features = z.copy()
    event_features.attrs.update(source_id=source_id, clock_id=calendar.clock_id)
    event_search = expected_sessions(
        calendar, [sid], first=signal_start, last=end
    ).assign(source_id=source_id)
    events = select_events(
        event_search,
        event_features,
        calendar=calendar,
        cooldown_sessions=config["cooldown_sessions"],
        cooldown_scope="per_stock",
    )
    events = events.loc[events.signal_session.ge(start)].copy()
    event_grid = expected_event_keys(events, config["revision_horizons"])
    outcomes = validation[
        ["series_id", "session", "stock_excess", "market_excess"]
    ].assign(
        clock_id=calendar.clock_id,
        source_id=source_id,
        status=np.where(
            validation.paired_return_available, "available", "missing_pair"
        ),
    )
    # A is a common, tradable fixed-coefficient diagnostic. Its window exclusions
    # differ explicitly from B, which retains verified terminal return outcomes.
    can_trade = (
        frame.stock_can_trade.fillna(False) & frame.market_can_trade.fillna(False)
    ).astype(bool)
    trade_by_date = pd.Series(can_trade.to_numpy(), index=frame.session)
    outcome_nontradable = ~validation.session.map(trade_by_date).fillna(False)
    outcomes.loc[outcome_nontradable, "status"] = "nontradable_window"
    outcomes.loc[validation.is_terminal.fillna(False).to_numpy(), "status"] = (
        "terminal_window"
    )
    for name, forecast in forecasts.items():
        instructions = hedge_instructions(
            forecast,
            strategy_id=name,
            hedge_id=SPY_PERMNO,
            band=float(config["band"]),
            limits=limits,
        )
        daily[name] = replay_returns(
            calendar,
            returns,
            instructions,
            series_id=sid,
            hedge_id=SPY_PERMNO,
            strategy_id=name,
            policy=policy,
            first_session=start,
            last_session=end,
            liquidation_session=end,
        )
        revision = revision_targets(forecast, limits=limits)
        execution_dates = revision.signal_session.map(lambda s: calendar.shift(s, 1))
        executable = execution_dates.map(trade_by_date).fillna(False).astype(bool)
        revision.loc[revision.status.eq("available") & ~executable, "status"] = (
            "nontradable_execution"
        )
        revisions[name] = score_revisions(
            events,
            revision,
            outcomes,
            calendar=calendar,
            horizons=config["revision_horizons"],
            split_end=end,
            window_admission=config["window_admission"],
        )
        fc_rows = forecast.rows.query("horizon==2").loc[
            lambda q: q.signal_session.ge(start)
        ]
        live = validation.set_index("session").stock_can_trade.fillna(False)
        live_rows = fc_rows.loc[fc_rows.signal_session.map(live).fillna(False)]
        instruction_diagnostics.append(
            dict(
                series_id=sid,
                method=name,
                signals=len(fc_rows),
                available_signals=int(fc_rows.status.eq("available").sum()),
                tradable_signals=len(live_rows),
                tradable_available=int(live_rows.status.eq("available").sum()),
                clipped_signals=int(
                    (
                        live_rows.beta_level.lt(limits[0])
                        | live_rows.beta_level.gt(limits[1])
                    ).sum()
                ),
                mean_abs_target_change=float(
                    live_rows.beta_level.clip(*limits).diff().abs().mean()
                ),
            )
        )
    evaluation = evaluate_replays(
        expected,
        daily,
        allowed_exclusions={"no_opening_exposure", "missing_return"},
        tail_probability=config["tail_probability"],
    )
    event_evaluation = paired_event_losses(
        event_grid,
        revisions,
        allowed_exclusions={
            "missing_reference",
            "missing_prior_forecast",
            "missing_features",
            "missing_expert",
            "outside_clock",
            "outside_window",
            "missing_pair",
            "nontradable_window",
            "terminal_window",
            "nontradable_execution",
        },
        weighting=config["revision_weighting"],
    )
    coverage = (
        evaluation.coverage.groupby(["method", "coverage", "status"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    event_coverage = (
        event_evaluation.coverage.groupby(
            ["method", "coverage", "status"], dropna=False
        )
        .size()
        .rename("count")
        .reset_index()
    )
    terminal = validation.is_terminal.fillna(False).astype(bool)
    terminal_counts = dict(
        series_id=sid,
        terminal_records=int(terminal.sum()),
        unknown_terminal_returns=int(
            (terminal & ~validation.paired_return_available).sum()
        ),
        held_unknown_terminal=int(
            (
                terminal.to_numpy()
                & daily[primary].beginning_stock_exposure.gt(0).to_numpy()
                & daily[primary].status.eq("missing_return").to_numpy()
            ).sum()
        ),
    )
    compact = evaluation.daily.assign(series_id=sid)
    result = dict(
        daily=compact,
        stocks=evaluation.stocks,
        summary=evaluation.summary,
        coverage=coverage,
        events=event_evaluation.paired,
        event_coverage=event_coverage,
        diagnostics=pd.DataFrame(instruction_diagnostics),
        terminal=terminal_counts,
        runtime=time.monotonic() - begin,
    )
    payload = pickle.dumps({"fingerprint": fingerprint, "result": result}, protocol=5)
    with _atomic_output(checkpoint) as pending, pending.open("wb") as stream:
        stream.write(payload)
        stream.write(hashlib.sha256(payload).digest())
    with _atomic_output(account) as pending:
        compact.to_parquet(pending, index=False)
    return result
