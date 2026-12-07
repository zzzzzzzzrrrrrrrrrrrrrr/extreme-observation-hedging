"""Calibrate the directional rules on simulated nulls and replay sealed Step 8 v2 paths."""

import argparse
import importlib.metadata
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.models.methods import step8_bswa_state as c1
from hedging.models.methods import step8_directional as v3
from hedging.paths import project_root
from step8_development_inputs import sha, verified
from step8_model_experiment import load_suites, write_json
from step8_v2_inputs import check_parent, read_json

NAMES = ("v3_confirm", "v3_null")
CLOCK = ["series_id", "session"]
LEVELS = [f"{m}_h{h}" for m in ("bswa", "v2_b_overlay") for h in (2, 3)]


def scope(v1, parent, out):
    root = project_root()
    design = root / "notebooks/step8-v3-design.md"
    out.mkdir(parents=True, exist_ok=True)
    locked = out / "locked-design.md"
    if not locked.exists():
        with locked.open("xb") as f:
            f.write(design.read_bytes())
    verified(locked, sha(design))
    manifest = read_json(parent / "delivery-manifest.json")
    verified(v1 / "run-manifest.json", manifest["v1_parent"])
    for n in (
        "locked-protocol.json",
        "model-freeze.json",
        "inputs/fresh-freeze.json",
        "predictions.json",
    ):
        verified(parent / n, manifest["artifact_sha256"][n])
    for n, h in manifest["source_sha256"].items():
        verified(root / n, h)
    protocol = read_json(
        verified(
            parent / "locked-protocol.json",
            sha(root / "notebooks/step8-v2-protocol.json"),
        )
    )
    archive = check_parent(v1, protocol)
    overlay = read_json(parent / "model-freeze.json")
    fresh = read_json(parent / "inputs/fresh-freeze.json")
    predictions = read_json(parent / "predictions.json")
    if (
        manifest["protocol"] != protocol["protocol"]
        or manifest["law"] != archive["law_sha256"]
        or fresh["law"] != manifest["law"]
    ):
        raise ValueError("v2 delivery and v1 simulator identity disagree")
    verified(v1 / "run-manifest.json", overlay["v1_parent"])
    verified(v1 / "run-manifest.json", fresh["v1_parent"])
    for name, digest in fresh["tables"].items():
        verified(parent / "inputs" / name, digest)
    for path in (
        parent / "locked-protocol.json",
        parent / "model-freeze.json",
        parent / "inputs/fresh-freeze.json",
    ):
        verified(path, predictions["binding"][path.name])
    return archive


def inputs_for_rule(frame):
    return frame[[*CLOCK, *(["variant"] if "variant" in frame else []), *LEVELS]]


def calibration_signals(v1, parent, rho):
    """Read all stored dates in each eligible calibration family before applying supervision."""
    models = v1 / "models"
    record = read_json(models / "model-freeze.json")
    bank = load_suites(models)["sensitivity"].groups["bo"]
    seal = read_json(parent / "model-freeze.json")
    with verified(parent / "overlay.pickle", seal["model"]).open("rb") as f:
        heads = pickle.load(f)
    roster = pd.read_csv(v1 / "inputs/requested-families.csv").set_index("family")
    stocks = pd.read_csv(v1 / "inputs/stock-splits.csv").set_index("stock_id").role
    columns = list(
        dict.fromkeys(
            [
                *c1.OBSERVABLE_COLUMNS,
                "mechanism",
                "variant",
                "supervised",
                "base_weight",
                "family_id",
                "stock_id",
            ]
        )
    )
    shards = []
    for name, h in record["input_family_hashes"]["calibration"].items():
        path = verified(v1 / "inputs/calibration" / f"{name}.parquet", h)
        f = pd.read_parquet(path, columns=columns)
        row = roster.loc[name]
        if (
            row.role != "calibration"
            or stocks.loc[row.stock] != "calibration"
            or not f.family_id.eq(name).all()
            or not f.stock_id.eq(row.stock).all()
            or not f.session.dt.year.between(2011, 2012).all()
            or not f.variant.eq("ordinary").all()
        ):
            raise ValueError("Invalid calibration family identity or clock")
        shards.append(f)
    frame = pd.concat(shards, ignore_index=True)
    x = frame.loc[:, bank.columns].to_numpy(dtype=float)
    finite = np.isfinite(x).all(axis=1)
    probability = np.full(len(frame), np.nan)
    probability[finite] = bank.probabilities(bank.best_classifier, x[finite])[-1][
        :, list(MECHANISMS).index("B")
    ]
    observed = frame[[*c1.OBSERVABLE_COLUMNS, "variant"]]
    levels = c1.predict_candidates(heads, observed, probability)
    data = frame[[*CLOCK, "variant"]].copy()
    for h in (2, 3):
        data[f"bswa_h{h}"] = frame.bswa_beta
        data[f"v2_b_overlay_h{h}"] = levels[f"v2_b_overlay_h{h}"]
    proposals = v3.proposal_table(data, rho)
    return pd.concat(
        [proposals, frame[["mechanism", "supervised", "variant", "base_weight"]]],
        axis=1,
    ).assign(role="calibration"), len(shards)


def calibrate(v1, parent, out, calibration):
    v1, parent, out = map(Path, (v1, parent, out))
    archive = scope(v1, parent, out)
    bundle = Path(calibration)
    bundle_manifest = read_json(
        verified(bundle / "manifest.json", archive["calibration_manifest_sha256"])
    )
    if bundle_manifest["law"] != archive["law_sha256"]:
        raise ValueError("The supplied Step 7 bundle differs from the v1 run")
    law = verified(
        bundle / bundle_manifest["files"]["final_fit"], archive["law_sha256"]
    )
    law_spec = read_json(law)
    if (
        law_spec["dgp_id"] != archive["dgp_id"]
        or law_spec["dgp_version"] != archive["dgp_version"]
    ):
        raise ValueError("Unexpected generator specification")
    half = float(law_spec["episodes"]["persistent"]["half"])
    if not np.isfinite(half) or half <= 0:
        raise ValueError("The persistent B mark requires a positive finite half-life")
    rho = 2 ** (-1 / half)
    root = project_root()
    specs = {
        str(p.relative_to(root)): sha(p) for p in (Path(v3.__file__), Path(__file__))
    }
    binding = dict(
        design=sha(out / "locked-design.md"),
        v2=sha(parent / "delivery-manifest.json"),
        law=sha(law),
        programs=specs,
    )
    receipt = out / "calibration-freeze.json"
    if receipt.exists():
        data = read_json(receipt)
        if data["binding"] != binding:
            raise ValueError(
                "Calibration program or protocol changed; choose a separate run"
            )
        verified(out / "calibration-null.csv", data["audit"])
        return data
    prop, n = calibration_signals(v1, parent, rho)
    radii, audit = v3.calibrate_null(prop)
    audit.to_csv(out / "calibration-null.csv", index=False)
    sealed = dict(
        binding=binding,
        radii={str(k): float(v) for k, v in radii.items()},
        rho=rho,
        half_life=half,
        families=n,
        audit=sha(out / "calibration-null.csv"),
    )
    write_json(receipt, sealed)
    return sealed


def make_panels(parent, out, seal):
    receipt = read_json(parent / "predictions.json")
    radii = {int(k): v for k, v in seal["radii"].items()}
    panels = {"real": [], "sim": []}
    activation = []
    for name, digest in receipt["files"].items():
        frame = pd.read_parquet(verified(parent / "predictions" / name, digest))
        if not frame.session.dt.year.between(2006, 2014).all():
            raise ValueError("Step 8 panel exceeds development")
        observed = inputs_for_rule(frame)
        levels = v3.predict_directional(observed, seal["rho"], radii)
        panel = pd.concat([frame, levels], axis=1)
        kind = name.split("-")[0]
        panels[kind].append(panel)
        prop = v3.proposal_table(observed, seal["rho"])
        if kind == "sim":
            supervised = frame.supervised
            groups = frame.variant.where(frame.variant.ne("ordinary"), frame.mechanism)
        else:
            supervised = pd.Series(True, index=frame.index)
            groups = pd.Series("all", index=frame.index)
        for h in (2, 3):
            mask = prop[f"pair_ready_h{h}"] & supervised
            diagnostic = pd.DataFrame(
                {
                    "group": groups[mask],
                    "raw_nonzero": prop.loc[mask, f"raw_h{h}"].ne(0),
                    "confirmed_nonzero": prop.loc[mask, f"confirmed_h{h}"].ne(0),
                    "null_nonzero": prop.loc[mask, f"confirmed_h{h}"]
                    .abs()
                    .gt(radii[h]),
                    "published_c1_nonzero": frame.loc[mask, f"v2_b_overlay_h{h}"].ne(
                        frame.loc[mask, f"bswa_h{h}"]
                    ),
                    "published_d1_nonzero": levels.loc[mask, f"v3_confirm_h{h}"].ne(
                        frame.loc[mask, f"bswa_h{h}"]
                    ),
                    "published_d2_nonzero": levels.loc[mask, f"v3_null_h{h}"].ne(
                        frame.loc[mask, f"bswa_h{h}"]
                    ),
                    "pairs": 1,
                }
            )
            activation.append(
                diagnostic.groupby("group")
                .sum()
                .reset_index()
                .assign(population=kind, horizon=h)
            )
    summary = (
        pd.concat(activation)
        .groupby(["population", "group", "horizon"])
        .sum()
        .reset_index()
    )
    for col in [c for c in summary if c.endswith("nonzero")]:
        summary[col] = summary[col] / summary.pairs
    summary.to_csv(out / "activation.csv", index=False)
    return (pd.concat(panels[k], ignore_index=True) for k in ("real", "sim"))


def run(v1, parent, out, calibration):
    from step8_v3_evaluation import evaluate_v3

    v1, parent, out = map(Path, (v1, parent, out))
    seal = calibrate(v1, parent, out, calibration)
    real, sim = make_panels(parent, out, seal)
    fresh = read_json(parent / "inputs/fresh-freeze.json")
    admissions = pd.read_csv(parent / "inputs/family-admissions.csv")
    admitted = set(admissions.loc[admissions.accepted, "family"])
    if set(sim.family_id) != admitted or len(admitted) != fresh["admitted"]:
        raise ValueError(
            "Scoring must reuse every family admitted to the paired v2 test"
        )
    siblings = sim[["family_id", "variant", "mechanism"]].drop_duplicates()
    required = {("ordinary", s) for s in MECHANISMS} | {("Vx1.5", "V"), ("Vx2", "V")}
    if any(
        set(zip(part.variant, part.mechanism, strict=True)) != required
        for _, part in siblings.groupby("family_id", sort=False)
    ):
        raise ValueError(
            "A v2 family lacks its declared paired ordinary/stress siblings"
        )
    energy = read_json(v1 / "inputs/input-freeze.json")["energy_cut"]
    tables = evaluate_v3(real, sim, out / "evaluation", energy)
    sources = [
        project_root() / "notebooks/step8_v3_evaluation.py",
        project_root() / "notebooks/step8_v3_experiment.py",
        Path(v3.__file__),
    ]
    manifest = dict(
        calibration=sha(out / "calibration-freeze.json"),
        predictions_parent=sha(parent / "predictions.json"),
        files={p.name: sha(p) for p in sorted((out / "evaluation").glob("*.csv"))},
        activation=sha(out / "activation.csv"),
        sources={str(p.relative_to(project_root())): sha(p) for p in sources},
        versions={
            k: importlib.metadata.version(k)
            for k in ("numpy", "pandas", "scikit-learn", "scipy")
        },
    )
    write_json(out / "evaluation-manifest.json", manifest)
    return tables


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("calibrate", "run"))
    for key in ("v1", "parent", "out", "calibration"):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    (calibrate if args.action == "calibrate" else run)(
        args.v1, args.parent, args.out, args.calibration
    )
