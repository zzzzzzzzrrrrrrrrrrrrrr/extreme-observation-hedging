"""Explicit input and sample orchestration for the current full-stack study.

Importing this module does not read data or run an experiment. Candidate methods
remain in hedging.*.methods; this file only composes their public interfaces.
"""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from hedging.domain import PairSelection
from hedging.features.methods.causal import FeatureSettings, build_features
from hedging.features.methods.market_residual_features import (
    EvidenceSettings,
    build_evidence_features,
)
from hedging.models import Experiment, Signals
from hedging.models.training import prepare_population
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference
from hedging.samples import SamplePlan, build_samples
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.fixed_market import (
    FixedMarketFamily,
    OnsetCollision,
    load_frozen_law,
)


FEATURE_COLUMNS = (
    "beta_before",
    "beta_se_before",
    "standardized_residual",
    "market_excess",
    "market_volatility",
    "fast_minus_slow_beta",
    "bounded_market_residual_score",
    "local_residual_reversal",
    "residual_energy_switch",
)
FEATURE_SPEC_ID = "ew63-cumulative60-evidence/v1/compact_both"
REFERENCE = ReferenceSettings(half_life=63, min_observations=60, shrinkage=0.1)
FEATURES = FeatureSettings(
    lookback_sessions=63,
    min_periods=20,
    fast_half_life=21,
    slow_half_life=126,
    event_threshold=3,
    beta_shrinkage=0.1,
)
EVIDENCE = EvidenceSettings(
    bounded_window=21,
    contribution_cap=2,
    market_lookback=63,
    market_min_periods=20,
    recent_energy_window=21,
    previous_energy_window=63,
)
ROLES = {
    "training": (512, "2008-01-01", "2009-12-31"),
    "probability_calibration": (512, "2010-01-01", "2010-06-30"),
    "tuning": (512, "2010-07-01", "2010-12-31"),
    "final_evaluation": (1024, "2011-01-01", "2011-12-31"),
}
ROLE_PURPOSES = {
    "training": "supervised fitting",
    "probability_calibration": "temperature only",
    "tuning": "alarm cutoff only; no hyperparameter selection",
    "final_evaluation": "2011 adaptive development comparison; not final holdout",
}
REQUIRED_INPUTS = (
    "background-fit.json",
    "intervention-fit.json",
    "manifest.json",
    "market-through-2011.npz",
    "prior-intervention-fit.json",
    "training-V-marks.parquet",
    "training-anchors.parquet",
    "training-episodes.parquet",
    "training-o.parquet",
)


def approved_protocol():
    """The user-approved single configuration, with explicit reporting semantics."""
    return {
        "experiment_id": "current-fullstack-development-20261208-v1",
        "master_seed": 2026120810,
        "feature_spec_id": FEATURE_SPEC_ID,
        "feature_columns": list(FEATURE_COLUMNS),
        "reference": asdict(REFERENCE),
        "features": asdict(FEATURES),
        "evidence": asdict(EVIDENCE),
        "roles": {
            role: dict(requests=n, first=first, last=last, purpose=ROLE_PURPOSES[role])
            for role, (n, first, last) in ROLES.items()
        },
        "path": {"warmup": 252, "signals": 22, "target_tail": 3},
        "sampling": {
            "anchor": "uniform stock, then uniform eligible frozen anchor",
            "market": "uniform eligible contiguous market window within role",
            "rejections": "reject all siblings on OnsetCollision; no replacement",
            "count_unit": "candidate family requests, not retained families",
        },
        "hgb": {
            "max_leaf_nodes": 7,
            "max_iter": 100,
            "learning_rate": 0.05,
            "min_samples_leaf": 40,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": 2026120731,
        },
        "ridge": {"regularization": 0.1, "horizons": [2, 3]},
        "temperature_bounds": [0.25, 4.0],
        "target_prior": {state: 0.25 for state in ("N", "O", "V", "B")},
        "alarm": {
            "probability_stage": "target_adjusted",
            "n_path_probability": 0.05,
            "window": 22,
            "order_statistic": "ceil(0.95 * (retained_N_families + 1))",
            "comparison": "strictly_greater",
            "non_detection_delay": 22,
            "controls_trading": False,
        },
        "strategy": {
            "initial_ratio": 1.0,
            "limits": [-1.0, 3.0],
            "band": 0.0,
            "execution_delay": 1,
            "first_affected_return_horizon": 2,
            "accounting": "idealized excess-return replay; turnover proxy only",
            "fallback": "EW forecast; no new instruction if EW unavailable",
        },
        "event_diagnostic": {
            "absolute_standardized_residual_threshold": 3.0,
            "cooldown_sessions": 0,
            "model_horizons": [2, 3],
            "return_scoring_horizons": [1],
            "hedge_rule": "existing revision_targets common-reference-start rule",
            "prior_signal_for_inference_only": True,
        },
        "inference": {
            "draws": 999,
            "confidence": 0.95,
            "real_calendar_block_length": 21,
            "seed": 2026120811,
            "conditional_on": "fitted models, law, anchors and market design",
        },
        "real_replay": {
            "cohort": "unchanged 2005 fixed cohort; no anchor-eligibility subset",
            "first_scored_year": 2011,
            "last_scored_year": 2011,
            "reserved_development": [2012, 2014],
            "sealed": [2015, 2025],
            "access_control": "protocol-limited reads; no account-level physical isolation",
            "rf_unit": "decimal; retained provider-unit assumption",
        },
    }


def write_json(path, payload):
    """Write an explicit experiment artifact, preserving normal JSON types."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def verify_simulation_inputs(directory, lock_path):
    """Verify only the listed development-only files; never follow source paths."""
    directory, lock_path = Path(directory), Path(lock_path)
    if not directory.is_absolute() or not lock_path.is_absolute():
        raise ValueError("Private inputs must be explicitly configured absolute paths")
    lock = json.loads(lock_path.read_text())
    if pd.Timestamp(lock["retained_market_end"]) > pd.Timestamp("2011-12-31"):
        raise ValueError("The independent market input extends beyond this experiment")
    hashes = {}
    for name in REQUIRED_INPUTS:
        with (directory / name).open("rb") as stream:
            digest = sha256(stream.read()).hexdigest()
        if digest != lock["inputs"]["inputs/" + name]:
            raise ValueError(f"Independent input digest changed: {name}")
        hashes[name] = digest
    manifest = json.loads((directory / "manifest.json").read_text())
    return {
        "files": hashes,
        "manifest": manifest,
        "market_end": lock["retained_market_end"],
    }


def load_simulation_inputs(directory, verified):
    """Load the verified frozen law, anchors and independent market calendar."""
    directory = Path(directory)
    manifest = verified["manifest"]
    if pd.Timestamp(manifest["training_start"]) < pd.Timestamp(
        "2006-01-01"
    ) or pd.Timestamp(manifest["training_end"]) > pd.Timestamp("2009-12-31"):
        raise ValueError("Frozen calibration must be restricted to 2006–2009")
    law = load_frozen_law(
        expected_sha256=manifest["law"],
        **{key: directory / name for key, name in manifest["files"].items()},
    )
    anchors = pd.read_parquet(directory / "training-anchors.parquet")
    if not anchors.session.between("2006-01-01", "2009-12-31").all():
        raise ValueError("Training anchors extend outside the permitted fit interval")
    if not (
        np.isfinite(anchors[["beta_after", "residual_sd"]]).all().all()
        and anchors.residual_sd.gt(0).all()
    ):
        raise ValueError("Frozen anchors must have finite beta and positive scale")
    with np.load(directory / "market-through-2011.npz", allow_pickle=False) as data:
        market = pd.Series(
            data["x"], index=pd.DatetimeIndex(data["sessions"]), name="x"
        )
    if (
        not market.index.is_unique
        or not market.index.is_monotonic_increasing
        or market.index.min() < pd.Timestamp("2006-01-01")
        or market.index.max() > pd.Timestamp("2011-12-31")
        or not np.isfinite(market).all()
    ):
        raise ValueError("Independent market data has an invalid clock or access range")
    return law, anchors, market


def _seed(master, *parts):
    text = json.dumps([int(master), *parts], sort_keys=True).encode()
    return int.from_bytes(sha256(text).digest()[:8], "big")


def planned_requests(anchors, market, protocol):
    """Freeze all request choices before generating or seeing model outcomes."""
    warmup, signals, tail = (
        protocol["path"][k] for k in ("warmup", "signals", "target_tail")
    )
    length = warmup + signals + tail
    groups = list(anchors.groupby("series_id", sort=True))
    requests = []
    for role, spec in protocol["roles"].items():
        first, last = pd.Timestamp(spec["first"]), pd.Timestamp(spec["last"])
        starts = [
            i
            for i in range(1, len(market) - length + 1)
            if market.index[i + warmup] >= first
            and market.index[i + length - 1] <= last
        ]
        if not starts:
            raise ValueError(f"No complete 277-session design for {role}")
        for index in range(spec["requests"]):
            seed = _seed(protocol["master_seed"], role, index)
            rng = np.random.default_rng(seed)
            stock, rows = groups[int(rng.integers(len(groups)))]
            anchor = rows.iloc[int(rng.integers(len(rows)))]
            start = int(rng.choice(starts))
            family_id = sha256(
                f"{protocol['experiment_id']}:{role}:{index}".encode()
            ).hexdigest()
            requests.append(
                dict(
                    family_id=family_id,
                    role=role,
                    request_index=index,
                    seed=seed,
                    anchor_stock=int(stock),
                    anchor_date=anchor.session,
                    base_beta=float(anchor.beta_after),
                    residual_scale=float(anchor.residual_sd),
                    market_start=start,
                    first_signal=market.index[start + warmup],
                    last_signal=market.index[start + warmup + signals - 1],
                    last_target=market.index[start + length - 1],
                )
            )
    return pd.DataFrame(requests)


def observable_features(reference):
    """Combine the existing feature producers once, retaining event diagnostics."""
    base = build_features(reference, FEATURES)
    extras = build_evidence_features(reference, EVIDENCE)
    return base.merge(extras, on=["series_id", "session"], validate="one_to_one")


def generate_prepared_families(law, market, requests, output, protocol):
    """Generate whole families and cache public records without refitting the law."""
    output = Path(output)
    destination = output / "families"
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Use an empty family destination; do not mix generations")
    requests.to_parquet(output / "requests.parquet", index=False)
    warmup, signals, tail = (
        protocol["path"][k] for k in ("warmup", "signals", "target_tail")
    )
    length = warmup + signals + tail
    selection = PairSelection(
        stock_terminal=True,
        stock_unknown=True,
        market_terminal=True,
        market_unknown=True,
    )
    receipts, manifests, calendars = [], [], {}
    for index, row in enumerate(requests.to_dict("records")):
        start = row["market_start"]
        window = market.iloc[start : start + length]
        generator = FixedMarketFamily(
            law=law,
            market=window,
            base_beta=row["base_beta"],
            residual_scale=row["residual_scale"],
            onset=warmup,
            previous_session=market.index[start - 1],
            preceding_market=tuple(market.iloc[max(0, start - 20) : start]),
        )
        request = FamilyRequest(
            row["family_id"],
            row["seed"],
            dict(zip(("N", "O", "V", "B"), range(4), strict=True)),
        )
        try:
            family = run_monte_carlo(generator, [request])[0]
        except OnsetCollision:
            receipts.append({**row, "status": "onset_collision"})
            continue
        clock = family.history.calendar
        if (
            len(clock.sessions) != length
            or clock.sessions[warmup] != row["first_signal"]
        ):
            raise ValueError("Generated clock differs from the frozen request")
        reference = estimate_reference(
            family.history,
            REFERENCE,
            residual_selection=selection,
            update_selection=selection,
            start=clock.sessions[0],
            end=clock.sessions[-1],
        )
        feature_frame = observable_features(reference)
        artifact = family.feature_artifact(
            lambda history: feature_frame[
                ["series_id", "session", *FEATURE_COLUMNS]
            ].copy(),
            feature_spec_id=FEATURE_SPEC_ID,
        )
        item = dict(
            family=family,
            reference=reference,
            features=feature_frame,
            artifact=artifact,
            request=row,
        )
        path = destination / (row["family_id"] + ".pkl")
        with path.open("wb") as stream:
            pickle.dump(item, stream, protocol=pickle.HIGHEST_PROTOCOL)
        manifests.append(family.path_manifest)
        calendars[clock.clock_id] = clock
        receipts.append(
            {**row, "status": "retained", "generation_id": family.generation_id}
        )
        if (index + 1) % 50 == 0:
            print(
                f"Prepared {index + 1}/{len(requests)} candidate families", flush=True
            )
    receipts = pd.DataFrame(receipts)
    receipts.to_parquet(output / "family-receipts.parquet", index=False)
    if not manifests:
        raise ValueError("No family was retained")
    manifest = pd.concat(manifests, ignore_index=True)
    manifest.to_parquet(output / "path-manifest.parquet", index=False)
    retained = receipts.loc[receipts.status.eq("retained")]
    plan = SamplePlan(
        manifest,
        family_splits=dict(zip(retained.family_id, retained.role, strict=True)),
        calendars=calendars.values(),
    )
    return receipts, plan


def prepare_role_populations(output, receipts, plan, protocol):
    """Use the unchanged sample and model-admission contracts for each role."""
    source = next(iter(plan.paths.values()))
    experiment = Experiment(
        protocol["experiment_id"],
        plan.plan_id,
        source.dgp_id,
        source.dgp_version,
        FEATURE_SPEC_ID,
        "equal-family-state-signal/v1",
    )
    populations = {}
    for role in protocol["roles"]:
        rows = receipts.loc[receipts.status.eq("retained") & receipts.role.eq(role)]
        batches, windows, path_ids = [], {}, []
        for row in rows.to_dict("records"):
            with (Path(output) / "families" / (row["family_id"] + ".pkl")).open(
                "rb"
            ) as stream:
                item = pickle.load(stream)
            family, artifact = item["family"], item["artifact"]
            ids = family.path_manifest.series_id.tolist()
            bounds = (row["first_signal"], row["last_signal"], row["last_target"])
            batch = build_samples(
                artifact,
                family.truth,
                family.history.calendar,
                reference=artifact,
                feature_columns=FEATURE_COLUMNS,
                plan=plan,
                path_ids=ids,
                first_signal=bounds[0],
                last_signal=bounds[1],
                last_target=bounds[2],
            )
            if len(batch.features) != 4 * protocol["path"]["signals"]:
                raise ValueError(
                    "Each family must deliver four complete signal windows"
                )
            batches.append(batch)
            windows.update(dict.fromkeys(ids, bounds))
            path_ids.extend(ids)
        populations[role] = prepare_population(
            batches,
            plan=plan,
            experiment=experiment,
            role=role,
            windows=windows,
            weights=1.0,
            path_ids=path_ids,
            feature_columns=FEATURE_COLUMNS,
        )
    return populations


def family_inference_signals(item):
    """Include the prior close for h3 inference, outside all supervised samples."""
    family, request = item["family"], item["request"]
    clock = family.history.calendar
    prior = clock.sessions[clock.position(request["first_signal"]) - 1]
    frame = item["features"]
    frame = frame.loc[
        frame.session.between(prior, request["last_signal"]),
        ["series_id", "session", *FEATURE_COLUMNS],
    ]
    artifact = family.feature_artifact(
        lambda history: frame.copy(), feature_spec_id=FEATURE_SPEC_ID
    )
    return Signals(
        artifact,
        clock,
        family.generation_id,
        FEATURE_SPEC_ID,
        feature_columns=FEATURE_COLUMNS,
    )


def _probability_rows(probabilities, item):
    """Attach evaluation truth after prediction, on the 22 declared signals."""
    request = item["request"]
    rows = probabilities.rows
    rows = rows.loc[
        rows.signal_session.between(request["first_signal"], request["last_signal"])
    ].copy()
    if not rows.status.eq("available").all():
        raise ValueError(
            "A declared simulation alarm path has unavailable probabilities"
        )
    manifest = item["family"].path_manifest
    rows = rows.merge(
        manifest[["series_id", "family_id", "mechanism", "innovation_group_id"]],
        on="series_id",
        validate="many_to_one",
    )
    clock = item["family"].history.calendar
    rows["offset"] = rows.signal_session.map(clock.position) - clock.position(
        request["first_signal"]
    )
    return rows


def evaluate_simulation(output, receipts, populations, plan, fits, protocol, policy):
    """Run the approved probability, beta, strategy and event comparisons."""
    from hedging.evaluation import evaluate_beta_forecasts
    from hedging.models.methods.reference_forecast import reference_forecasts
    from hedging.models.prior_adjustment import adjust_prior
    from fullstack_evaluation import (
        alarm_summary,
        probability_diagnostics,
        replay_and_revisions,
    )
    from fullstack_models import EW_METHOD, TARGET_PRIOR_ID, predict_models

    output = Path(output)
    destination = output / "simulation"
    destination.mkdir(exist_ok=True)
    retained = receipts.loc[receipts.status.eq("retained")]
    expected = populations["final_evaluation"].evaluation_targets(plan)
    expected_by_family = dict(tuple(expected.groupby("family_id", sort=False)))
    tables = {
        name: []
        for name in (
            "alarm-calibration",
            "probability-raw",
            "probability-calibrated",
            "probability-adjusted",
            "beta-summary",
            "beta-coverage",
            "beta-paired",
            "forecasts",
            "replay-summary",
            "replay-coverage",
            "replay-daily",
            "event-summary",
            "event-coverage",
            "event-paired",
            "instruction-audit",
        )
    }
    selection = PairSelection(
        stock_terminal=True,
        stock_unknown=True,
        market_terminal=True,
        market_unknown=True,
    )
    rows = retained.loc[retained.role.isin(["tuning", "final_evaluation"])]
    for index, request in enumerate(rows.to_dict("records")):
        with (output / "families" / (request["family_id"] + ".pkl")).open(
            "rb"
        ) as stream:
            item = pickle.load(stream)
        family = item["family"]
        signals = family_inference_signals(item)
        if request["role"] == "tuning":
            raw = fits.classifier.predict(signals)
            calibrated = fits.calibrator.apply(raw)
            adjusted = adjust_prior(
                calibrated,
                target_prior=protocol["target_prior"],
                target_prior_id=TARGET_PRIOR_ID,
            )
            tables["alarm-calibration"].append(_probability_rows(adjusted, item))
            continue
        predictions = predict_models(
            fits, signals, item["reference"], reference_spec_id="ew63-cumulative60/v1"
        )
        for name, probabilities in (
            ("probability-raw", predictions.raw_probabilities),
            ("probability-calibrated", predictions.calibrated_probabilities),
            ("probability-adjusted", predictions.adjusted_probabilities),
        ):
            tables[name].append(_probability_rows(probabilities, item))
        clock = family.history.calendar
        identity = dict(
            family_id=request["family_id"],
            innovation_group_id=family.path_manifest.innovation_group_id.iloc[0],
        )
        forecasts = {}
        for method, forecast in predictions.forecasts.items():
            if method == EW_METHOD:
                keys = signals.rows.loc[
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
                    signal_keys=keys,
                )
                delivered = populations["final_evaluation"].reference_evaluation_rows(
                    score_forecast
                )
            else:
                delivered = forecast.evaluation_rows()
            forecasts[method] = delivered.loc[
                delivered.signal_session.between(
                    request["first_signal"], request["last_signal"]
                )
            ].copy()
        beta = evaluate_beta_forecasts(
            expected_by_family[request["family_id"]],
            forecasts,
            calendar=clock,
            role="final_evaluation",
            target_prior=protocol["target_prior"],
            allowed_exclusions={
                "missing_features",
                "missing_reference",
                "missing_expert",
                "zero_adjusted_mass",
            },
        )
        for name in ("summary", "coverage", "paired"):
            tables["beta-" + name].append(getattr(beta, name).assign(**identity))
        for method, frame in forecasts.items():
            tables["forecasts"].append(frame.assign(method=method, **identity))
        warmup = protocol["path"]["warmup"]
        last_signal = clock.position(request["last_signal"])
        facts = family.history.at_session_closes()[["series_id", "session"]].assign(
            stock_can_trade=True, market_can_trade=True
        )
        replay = replay_and_revisions(
            family.history,
            item["reference"],
            item["features"],
            predictions,
            policy=policy,
            first=clock.sessions[warmup - 2],
            last=clock.sessions[last_signal + 2],
            score_first=clock.sessions[warmup + 2],
            score_last=clock.sessions[last_signal + 2],
            events_first=request["first_signal"],
            events_last=request["last_signal"],
            selection=selection,
            source_id=family.generation_id,
            execution_facts=facts,
            expected_signals=clock.sessions[warmup - 1 : last_signal + 1],
        )
        for name in (
            "replay-summary",
            "replay-coverage",
            "replay-daily",
            "event-summary",
            "event-coverage",
            "event-paired",
            "instruction-audit",
        ):
            frame = replay[name.replace("-", "_")]
            if "method" not in frame and "method" in frame.index.names:
                frame = frame.reset_index()
            tables[name].append(frame.assign(**identity))
        if (index + 1) % 25 == 0:
            print(
                f"Evaluated {index + 1}/{len(rows)} threshold/development families",
                flush=True,
            )
    combined = {}
    for name, frames in tables.items():
        frame = pd.concat(frames, ignore_index=True)
        frame.to_parquet(destination / (name + ".parquet"), index=False)
        combined[name] = frame
    alarms = alarm_summary(
        combined["alarm-calibration"],
        combined["probability-adjusted"],
        draws=protocol["inference"]["draws"],
        confidence=protocol["inference"]["confidence"],
        seed=protocol["inference"]["seed"],
    )
    for name, value in alarms.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(destination / ("alarm-" + name + ".csv"), index=False)
    write_json(
        destination / "alarm-settings.json",
        {k: v for k, v in alarms.items() if not isinstance(v, pd.DataFrame)},
    )
    probability = probability_diagnostics(
        combined["probability-raw"],
        combined["probability-calibrated"],
        combined["probability-adjusted"][["family_id", "mechanism", "offset"]],
        keys=["family_id", "mechanism", "offset"],
    )
    probability["summary"].to_csv(destination / "probability-summary.csv", index=False)
    probability["rows"].to_parquet(
        destination / "probability-scores.parquet", index=False
    )
    return {
        "alarm": alarms["summary"],
        "probability": probability["summary"],
        "beta": combined["beta-summary"],
        "replay": combined["replay-summary"],
        "events": combined["event-summary"],
    }
