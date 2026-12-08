"""Bind bounded inputs and program identities to reproducible Step 8 outputs."""

import argparse
import importlib.metadata
import json
from pathlib import Path
from shutil import which
import subprocess

import pandas as pd

from hedging.features.methods.step8 import FEATURE_SPEC_ID
from hedging.paths import project_root
from hedging.simulation.methods.fixed_market.frozen import DGP_ID, DGP_VERSION
from step8_development_inputs import (
    ROLE_YEARS,
    SEED,
    SLOW_SPEEDS,
    load_inputs,
    load_real_clock,
    prepare,
    sha,
    verified,
)
from step8_development_replay import economic_replay
from step8_model_experiment import fit_and_freeze, score_frozen, write_json
from step8_sample_delivery import load_sample_plan


def input_receipt(inputs, study, calibration, rf_unit):
    inputs = Path(inputs)
    checkout = project_root()
    archive = load_inputs(study, calibration, rf_unit=rf_unit)
    requests = pd.read_csv(inputs / "requested-families.csv")
    outcomes = pd.read_csv(inputs / "family-admissions.csv")
    joins = requests.merge(outcomes, on="family", validate="one_to_one")
    if len(joins) != len(requests) or len(joins) != len(outcomes):
        raise ValueError("Family admissions do not match the requested roster")
    for role, group in joins.groupby("role"):
        accepted = group.loc[group.accepted]
        folder = inputs / role
        if {p.stem for p in folder.glob("*.parquet")} != set(accepted.family):
            raise ValueError(f"Simulation files differ from {role} admissions")
        for row in accepted.itertuples():
            verified(folder / f"{row.family}.parquet", row.sha256)
            verified(inputs / row.sample_file, row.sample_sha256)
    plan = load_sample_plan(inputs)
    clock = load_real_clock(inputs)
    if not clock.sessions.equals(archive["market"].index) or (
        clock.previous_session != archive["previous_session"]
    ):
        raise ValueError("Saved observation calendar differs from the study")
    stocks = pd.read_csv(inputs / "stock-splits.csv")
    if set(stocks.stock_id) != set(archive["anchors"].series_id):
        raise ValueError("Family roster differs from eligible anchors")
    real = pd.read_csv(inputs / "real-inputs.csv")
    if sum(real.rows) != len(archive["market"]) * len(archive["cohort"]):
        raise ValueError("Incomplete scheduled development panel")
    for row in real.itertuples():
        if sha(inputs / "real" / row.file) != row.sha256:
            raise ValueError("Real prepared input differs from its receipt")
    pieces = [
        checkout / "notebooks/step8_development_inputs.py",
        checkout / "notebooks/step8_observables.py",
        checkout / "notebooks/step8_sample_delivery.py",
        checkout / "src/hedging/real_data/step8_study.py",
        *sorted((checkout / "src/hedging/features/methods/step8").glob("*.py")),
        *sorted(
            (checkout / "src/hedging/simulation/methods/fixed_market").glob("*.py")
        ),
    ]
    return dict(
        dgp_id=DGP_ID,
        dgp_version=DGP_VERSION,
        plan_id=plan.plan_id,
        law_sha256=archive["law"].fit_id,
        calibration_manifest_sha256=sha(Path(calibration) / "manifest.json"),
        feature_spec_id=FEATURE_SPEC_ID,
        seed=SEED,
        role_years=ROLE_YEARS,
        slow_ew_half_lives=SLOW_SPEEDS,
        input_hashes={
            p: sha(inputs / p)
            for p in (
                "requested-families.csv",
                "family-admissions.csv",
                "stock-splits.csv",
                "real-inputs.csv",
                "sample-plan.json",
                "source-calendar.json",
            )
        },
        program_hashes={str(p.relative_to(checkout)): sha(p) for p in pieces},
        development_market_hash=archive["market_sha256"],
        source_real_hashes=archive["source_real_hashes"],
        admitted={r: int(g.accepted.sum()) for r, g in joins.groupby("role")},
        simulation_stocks=int(stocks.stock_id.nunique()),
        real_stocks=len(archive["cohort"]),
        energy_cut=archive["energy_cut"],
        development_sessions=len(archive["market"]),
        market_first=str(archive["market"].index.min().date()),
        market_last=str(archive["market"].index.max().date()),
    )


def seal_inputs(inputs, study, calibration, *, rf_unit=None):
    path = Path(inputs) / "input-freeze.json"
    current = input_receipt(inputs, study, calibration, rf_unit)
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(current)):
            raise ValueError(
                "Input receipt mismatch. Use a separate output directory for a changed experiment."
            )
    else:
        write_json(path, current)
    return json.loads(path.read_text())


def record_outputs(out):
    out = Path(out)
    root = project_root()
    sources = [
        p
        for p in (root / "notebooks").glob("step8_*.py")
        if not p.name.startswith(("step8_v2", "step8_v3"))
    ]
    sources.extend(root / name for name in ("src/hedging/real_data/step8_study.py",))
    sources.extend((root / "src/hedging/features/methods/step8").glob("*.py"))
    sources.extend((root / "src/hedging/models/methods/step8_learning").glob("*.py"))
    for name in ("model-freeze.json", "independent-scoring.json"):
        if not (out / "models" / name).is_file():
            raise ValueError(f"Missing required model record: {name}")
    paths = [
        out / "inputs/input-freeze.json",
        out / "models/model-freeze.json",
        out / "models/independent-scoring.json",
        *sorted((out / "evaluation").glob("*.csv")),
    ]
    revision = None
    if which("git"):
        revision = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            or None
        )
    record = dict(
        code_revision=revision,
        source_sha256={str(p.relative_to(root)): sha(p) for p in sorted(sources)},
        artifacts={str(p.relative_to(out)): sha(p) for p in paths},
        versions={
            p: importlib.metadata.version(p)
            for p in ("numpy", "pandas", "scipy", "scikit-learn")
        },
        rates_one_way_bps=[1, 5, 10],
        block_sessions=20,
        bootstrap_draws=1999,
        bounds=[-1, 2],
        band_quantiles=[0.5, 0.75],
        partial_fraction=0.5,
        fee_scope="short-positive hedge coefficient turnover only, charged on eligible execution close",
    )
    write_json(out / "run-manifest.json", record)
    return record


def run_v1(study, calibration, output, *, rf_unit=None, workers=4):
    """Generate and seal each v1 stage using the supplied study and Step 7 bundle."""
    out = Path(output)
    inputs, models, evaluation = (
        out / name for name in ("inputs", "models", "evaluation")
    )
    delivery = out / "run-manifest.json"
    if not (inputs / "input-freeze.json").is_file():
        if inputs.exists() and any(inputs.iterdir()):
            raise ValueError(
                "Unsealed inputs already exist. Choose a fresh output directory."
            )
        print("Preparing the paired families and bounded real panel", flush=True)
        prepare(study, calibration, inputs, workers=workers, rf_unit=rf_unit)
    receipt = seal_inputs(inputs, study, calibration, rf_unit=rf_unit)
    freeze_path = models / "model-freeze.json"
    if not freeze_path.is_file():
        print("Fitting the v1 forecast models", flush=True)
        fit_and_freeze(inputs, models, workers=min(workers, 2))
    freeze = json.loads(freeze_path.read_text())
    for name, expected in freeze["source_hashes"].items():
        verified(project_root() / name, expected)
    for name, expected in freeze["roster_hashes"].items():
        verified(inputs / name, expected)
    for name, spec in freeze["models"].items():
        verified(models / f"{name}.pickle", spec["model_sha256"])
    scoring_path = models / "independent-scoring.json"
    if not scoring_path.is_file():
        print("Scoring the frozen models on held-out simulation families", flush=True)
        score_frozen(inputs, models)
    scoring = json.loads(scoring_path.read_text())
    verified(freeze_path, scoring["freeze"])
    for name, expected in scoring["outputs"].items():
        verified(models / name, expected)
    if delivery.is_file():
        record = json.loads(delivery.read_text())
        for name, expected in record["source_sha256"].items():
            verified(project_root() / name, expected)
        for name, expected in record["artifacts"].items():
            verified(out / name, expected)
    else:
        print("Evaluating simulated and historical hedge policies", flush=True)
        economic_replay(inputs, models, evaluation, receipt["energy_cut"])
        record_outputs(out)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "calibration", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rf-unit", choices=("decimal", "percent"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_v1(
        args.study,
        args.calibration,
        args.output,
        rf_unit=args.rf_unit,
        workers=args.workers,
    )
