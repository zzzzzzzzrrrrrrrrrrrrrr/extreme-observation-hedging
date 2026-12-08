"""Fit the two locked BSWA overlays, then replay them with frozen v1 controls."""

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.models import Forecasts
from hedging.models.api import forecast_grid
from hedging.models.methods.step8_bswa_state import (
    B_PREDICTORS,
    OBSERVABLE_COLUMNS,
    fit_heads,
    predict_candidates,
)
from hedging.paths import project_root
from step8_development_inputs import load_real_clock, sha, verified
from step8_development_replay import (
    MARKET_FIELDS,
    TRUTH_FIELDS,
    predict_batch,
    signal_batches,
)
from step8_hedge_evaluation import apply_matched_slow, attach_public_decisions
from step8_model_experiment import (
    _manifest,
    _role_frame,
    atomic_file,
    load_suites,
    posterior_for,
    write_json,
)
from step8_sample_delivery import load_sample_plan
from step8_v2_inputs import check_parent, lock_protocol, prepare_fresh, read_json


def fit_and_lock(v1, out):
    v1, out = Path(v1), Path(out)
    protocol = lock_protocol(out)
    check_parent(v1, protocol)
    fitted, freeze = out / "overlay.pickle", out / "model-freeze.json"
    source = project_root() / "src/hedging/models/methods/step8_bswa_state.py"
    if freeze.exists():
        record = read_json(freeze)
        verified(out / "locked-protocol.json", record["protocol"])
        verified(v1 / "run-manifest.json", record["v1_parent"])
        verified(v1 / "models/model-freeze.json", record["v1_freeze"])
        verified(fitted, record["model"])
        verified(source, record["head_source"])
        return record
    root = v1 / "inputs"
    previous = read_json(v1 / "models/model-freeze.json")
    columns = list(
        dict.fromkeys(
            [
                "series_id",
                "session",
                "mechanism",
                "stock_id",
                "family_id",
                "innovation_group_id",
                "variant",
                "supervised",
                "base_weight",
                "true_beta_h2",
                "true_beta_h3",
                *OBSERVABLE_COLUMNS,
            ]
        )
    )
    training, hashes = _role_frame(root, "training", *_manifest(root), columns)
    if hashes != previous["input_family_hashes"]["training"]:
        raise ValueError("Training family receipts differ from the frozen experiment")
    heads = fit_heads(training)
    suites = load_suites(v1 / "models")
    bank = suites["sensitivity"].groups["bo"]
    if tuple(bank.columns) != B_PREDICTORS or not np.allclose(
        bank.target, protocol["gate_prior_NOVB"]
    ):
        raise ValueError("Unexpected frozen BO feature order or target prior")
    with atomic_file(fitted) as tmp, tmp.open("wb") as stream:
        pickle.dump(heads, stream, protocol=pickle.HIGHEST_PROTOCOL)
    record = dict(
        protocol=sha(out / "locked-protocol.json"),
        model=sha(fitted),
        head_source=sha(source),
        v1_parent=sha(v1 / "run-manifest.json"),
        v1_freeze=sha(v1 / "models/model-freeze.json"),
        admission=heads.admission,
        training_stocks=int(training.stock_id.nunique()),
        training_families=len(hashes),
        gate=bank.best_classifier,
        temperature=bank.temperatures[bank.best_classifier],
        calibration_prior=bank.calibration_prior.tolist(),
        target_prior=bank.target.tolist(),
        class_order=list(MECHANISMS),
        calibration_families=len(previous["input_family_hashes"]["calibration"]),
        tuning_families=len(previous["input_family_hashes"]["tuning"]),
        calibration_note="Reused v1 tuned and temperature-calibrated BO classifier. New heads have fixed settings.",
    )
    write_json(freeze, record)
    return read_json(freeze)


def overlay_levels(batch, signals, suite, heads):
    """Align the adjusted, independently calibrated B posterior to the actual signal keys."""
    posterior = posterior_for(suite, signals, target_prior_id="sensitivity", group="bo")
    probability = posterior.rows.set_index(["series_id", "signal_session"]).B
    index = pd.MultiIndex.from_frame(batch[["series_id", "session"]])
    if (
        not index.is_unique
        or len(index) != len(probability)
        or not index.isin(probability.index).all()
    ):
        raise ValueError(
            "The BO posterior and observable batch have different signal keys"
        )
    p_b = probability.reindex(index).to_numpy(float)
    return predict_candidates(heads, batch.loc[:, OBSERVABLE_COLUMNS], p_b), p_b


def publish_overlays(batch, signals, levels, methods, suite, provenance):
    """Stamp finite, unclipped levels on the source's full two-horizon forecast grid."""
    levels = levels.set_axis(pd.MultiIndex.from_frame(batch[["series_id", "session"]]))
    grid = forecast_grid(signals)
    index = pd.MultiIndex.from_frame(grid[["series_id", "signal_session"]])
    aligned = levels.reindex(index)
    forecasts = {}
    for method in methods:
        values = np.where(
            grid.horizon.eq(2), aligned[f"{method}_h2"], aligned[f"{method}_h3"]
        )
        rows = grid.copy()
        inside = rows.status.eq("available")
        rows.loc[inside & ~np.isfinite(values), "status"] = "missing_overlay_inputs"
        rows["beta_level"] = np.where(rows.status.eq("available"), values, np.nan)
        forecasts[method] = Forecasts(
            signals,
            suite.experiment,
            method,
            rows,
            {"training_population_id": suite.population_ids["training"], **provenance},
        )
    return forecasts


def forecast_panel(
    frame, signals, suites, heads, slow, provenance, *, simulation, plan
):
    """Publish controls and overlays on the same verified observable source and clock."""
    old = predict_batch(frame, signals, suites, simulation=simulation)
    old = apply_matched_slow(old, slow, plan=plan)
    levels, prob = overlay_levels(frame, signals, suites["sensitivity"], heads)
    # Each shared revision uses the same target session for today's H2 and the previous H3.
    prior_revisions = [name for name in old if name.endswith("_revision_target")]
    controls = (
        "bswa",
        "primary_mixture",
        "primary_direct_ridge",
        "turnover_matched_ew",
    )
    context = [c for c in old if c.startswith("decision_")]
    actions = [
        "h2",
        "h3",
        "instruction_target",
        "instruction_status",
        "revision_target",
        "revision_status",
    ]
    pub = old[
        [
            *MARKET_FIELDS,
            *(TRUTH_FIELDS if simulation else []),
            *context,
            *(f"{m}_{suffix}" for m in controls for suffix in actions),
        ]
    ].copy()
    pub["v1_event_eligible"] = np.isfinite(old[prior_revisions]).all(axis=1)
    if simulation:
        pub["v1_beta_eligible"] = np.isfinite(
            frame[list(suites["primary"].common_columns)]
        ).all(axis=1)
        for column in ("supervised", "base_weight", "true_beta_h2", "true_beta_h3"):
            pub[column] = frame[column]
    pub["gate_probability_B"] = prob
    records = publish_overlays(
        frame,
        signals,
        levels,
        ("v2_b_overlay", "v2_normal_overlay"),
        suites["sensitivity"],
        provenance,
    )
    return attach_public_decisions(pub, records)


def prepare_forecasts(v1, out):
    v1, out = Path(v1), Path(out)
    protocol = lock_protocol(out)
    archive = check_parent(v1, protocol)
    freeze = fit_and_lock(v1, out)
    fresh = read_json(out / "inputs/fresh-freeze.json")
    verified(out / "locked-protocol.json", fresh["protocol"])
    verified(v1 / "run-manifest.json", fresh["v1_parent"])
    verified(Path(__file__).with_name("step8_v2_inputs.py"), fresh["source"])
    if fresh["law"] != archive["law_sha256"]:
        raise ValueError("Fresh family law differs from v1")
    for name, digest in fresh["tables"].items():
        verified(out / "inputs" / name, digest)
    with verified(out / "overlay.pickle", freeze["model"]).open("rb") as stream:
        heads = pickle.load(stream)
    suites = load_suites(v1 / "models")
    slow = pd.read_csv(v1 / "evaluation/real_slow_turnover.csv")
    output = out / "predictions"
    output.mkdir(exist_ok=True)
    origin = [
        out / "locked-protocol.json",
        out / "model-freeze.json",
        out / "inputs/fresh-freeze.json",
        Path(__file__),
    ]
    binding = {p.name: sha(p) for p in origin}
    index = out / "predictions.json"
    if index.exists():
        receipt = read_json(index)
        if receipt["binding"] != binding:
            raise ValueError(
                "Forecast code or model changed; use a fresh run directory"
            )
        for file, digest in receipt["files"].items():
            verified(output / file, digest)
        return receipt
    files, sources = {}, {}
    plan = load_sample_plan(out / "inputs")
    real_clock = load_real_clock(v1 / "inputs")
    provenance = {
        "overlay_model_sha256": freeze["model"],
        "overlay_protocol_sha256": freeze["protocol"],
        "gate_model_freeze_sha256": freeze["v1_freeze"],
        "gate_target_prior": "sensitivity",
        "gate_feature_group": "bo",
    }

    def save(target, frame, source_files, *, simulation):
        origin = (
            {"plan": plan}
            if simulation
            else {
                "source_id": f"study-step8:{next(iter(source_files.values()))}",
                "calendar": real_clock,
            }
        )
        batches = [
            forecast_panel(
                batch,
                signals,
                suites,
                heads,
                slow,
                provenance,
                simulation=simulation,
                plan=plan if simulation else None,
            )
            for batch, signals in signal_batches(frame, **origin)
        ]
        pd.concat(batches, ignore_index=True).to_parquet(target, index=False)
        files[target.name] = sha(target)
        sources[target.name] = source_files

    real_index = pd.read_csv(v1 / "inputs/real-inputs.csv")
    for i, r in enumerate(real_index.itertuples()):
        src = verified(v1 / "inputs/real" / r.file, r.sha256)
        f = pd.read_parquet(src)
        if not f.session.between(archive["market_first"], archive["market_last"]).all():
            raise ValueError("Real tape exceeds the bounded archive")
        target = output / f"real-{i:02d}.parquet"
        save(target, f, {r.file: r.sha256}, simulation=False)
    admissions = pd.read_csv(out / "inputs/family-admissions.csv").query("accepted")
    for offset in range(0, len(admissions), 24):
        pieces, members = [], {}
        for r in admissions.iloc[offset : offset + 24].itertuples():
            src = verified(out / "inputs/test" / f"{r.family}.parquet", r.sha256)
            pieces.append(pd.read_parquet(src))
            members[src.name] = r.sha256
        target = output / f"sim-{offset:03d}.parquet"
        save(target, pd.concat(pieces, ignore_index=True), members, simulation=True)
    receipt = dict(binding=binding, files=files, sources=sources)
    write_json(index, receipt)
    return receipt


def replay(v1, out):
    from step8_v2_evaluation import evaluate_v2

    v1, out = Path(v1), Path(out)
    receipt = prepare_forecasts(v1, out)

    def panel(prefix):
        return pd.concat(
            [
                pd.read_parquet(out / "predictions" / k)
                for k in sorted(receipt["files"])
                if k.startswith(prefix)
            ],
            ignore_index=True,
        )

    cut = read_json(v1 / "inputs/input-freeze.json")["energy_cut"]
    tables = evaluate_v2(
        panel("real-"),
        panel("sim-"),
        out / "evaluation",
        cut,
        plan=load_sample_plan(out / "inputs"),
    )
    checkout = project_root()
    components = [
        "locked-protocol.json",
        "model-freeze.json",
        "inputs/fresh-freeze.json",
        "predictions.json",
        *(f"evaluation/{name}.csv" for name in tables),
    ]
    sources = [
        Path(__file__),
        Path(__file__).with_name("step8_v2_evaluation.py"),
        Path(__file__).with_name("step8_v2_inputs.py"),
        checkout / "src/hedging/models/methods/step8_bswa_state.py",
    ]
    write_json(
        out / "delivery-manifest.json",
        dict(
            protocol=read_json(out / "locked-protocol.json")["protocol"],
            v1_parent=sha(v1 / "run-manifest.json"),
            law=read_json(v1 / "inputs/input-freeze.json")["law_sha256"],
            source_sha256={str(p.relative_to(checkout)): sha(p) for p in sources},
            artifact_sha256={n: sha(out / n) for n in components},
        ),
    )
    return tables


def run(study, calibration, v1, out, workers=4, *, rf_unit=None):
    """Fit the two overlays, generate their paired test bank, and seal the delivery."""
    fit_and_lock(v1, out)
    prepare_fresh(study, calibration, v1, out, workers, rf_unit=rf_unit)
    return replay(v1, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fit", "predict", "replay", "run"))
    parser.add_argument("v1", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--rf-unit", choices=("percent", "decimal"))
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    if a.action == "run":
        if a.study is None or a.calibration is None:
            parser.error("run requires --study and --calibration")
        run(a.study, a.calibration, a.v1, a.out, a.workers, rf_unit=a.rf_unit)
    else:
        {"fit": fit_and_lock, "predict": prepare_forecasts, "replay": replay}[a.action](
            a.v1, a.out
        )
