"""Pin the approved Step 7/8 archives and draw fresh test innovations on reserved tapes."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import pandas as pd

from hedging.paths import project_root
from step8_development_inputs import (
    Draw,
    load_inputs,
    planned_draws,
    setup_worker,
    sha,
    verified,
)
from step8_model_experiment import write_json


def read_json(path):
    return json.loads(Path(path).read_text())


def lock_protocol(out):
    source = project_root() / "notebooks/step8-v2-protocol.json"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "locked-protocol.json"
    if not path.exists():
        with path.open("xb") as handle:
            handle.write(source.read_bytes())
    verified(path, sha(source))
    return read_json(path)


def check_parent(v1, protocol):
    """Verify the specific v1 source and inputs underlying the reusable fitted controls."""
    manifest = read_json(v1 / "run-manifest.json")
    for name in (
        "inputs/input-freeze.json",
        "models/model-freeze.json",
        "evaluation/real_slow_turnover.csv",
    ):
        verified(v1 / name, manifest["artifacts"][name])
    root = project_root()
    freeze = read_json(v1 / "inputs/input-freeze.json")
    model = read_json(v1 / "models/model-freeze.json")
    if (
        freeze["dgp_version"] != protocol["law"]
        or freeze["dgp_id"] != protocol["dgp_id"]
        or not freeze.get("calibration_manifest_sha256")
        or model["feature_spec_id"] != freeze["feature_spec_id"]
        or model["seed"] != freeze["seed"]
        or freeze["market_first"] < "2006-01-01"
        or freeze["market_last"] > "2014-12-31"
    ):
        raise ValueError("Unexpected Step 7 development law")
    for sources in (
        freeze["program_hashes"],
        model["source_hashes"],
        manifest["source_sha256"],
    ):
        for name, digest in sources.items():
            verified(root / name, digest)
    for name, digest in freeze["input_hashes"].items():
        verified(v1 / "inputs" / name, digest)
    return freeze


def fresh_draws(roster):
    if roster.seed.duplicated().any() or not roster.seed.between(0, 2**32 - 1).all():
        raise ValueError("Frozen family seeds must be unique uint32 draws")
    return [
        replace(Draw(**r), family="v2-" + r["family"], seed=r["seed"] + 2**32)
        for r in roster.loc[roster.role.eq("test")].to_dict("records")
    ]


def prepare_fresh(study, calibration, v1, out, workers=4, *, rf_unit=None):
    v1, out = Path(v1), Path(out)
    protocol = lock_protocol(out)
    archive = check_parent(v1, protocol)
    verified(
        Path(calibration) / "manifest.json", archive["calibration_manifest_sha256"]
    )
    inputs = load_inputs(study, calibration, rf_unit=rf_unit)
    if (
        inputs["law"].fit_id != archive["law_sha256"]
        or inputs["market_sha256"] != archive["development_market_hash"]
        or inputs["source_real_hashes"] != archive["source_real_hashes"]
    ):
        raise ValueError("The supplied Step 7 bundle or bounded study differs from v1")
    binding = dict(
        protocol=sha(out / "locked-protocol.json"),
        law=inputs["law"].fit_id,
        v1_parent=sha(v1 / "run-manifest.json"),
        source=sha(Path(__file__)),
    )
    folder = out / "inputs"
    (folder / "test").mkdir(parents=True, exist_ok=True)
    receipt = folder / "fresh-freeze.json"
    if receipt.exists():
        record = read_json(receipt)
        if any(record.get(k) != v for k, v in binding.items()):
            raise ValueError(
                "Fresh family receipt differs from this protocol, parent or producer"
            )
        for file, digest in record["tables"].items():
            verified(folder / file, digest)
        return record
    roster = pd.read_csv(v1 / "inputs/requested-families.csv")
    draws = fresh_draws(roster)
    pd.DataFrame(draws).to_csv(folder / "requested-families.csv", index=False)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=setup_worker,
        initargs=(inputs, folder),
    ) as pool:
        results = planned_draws(pool, inputs, folder, draws)
    results.to_csv(folder / "family-admissions.csv", index=False)
    if set(results.loc[results.accepted, "family"]) != {
        p.stem for p in (folder / "test").glob("*.parquet")
    }:
        raise ValueError("Fresh admission records and generated test archives differ")
    result = dict(
        **binding,
        attempted=len(results),
        admitted=int(results.accepted.sum()),
        tables={
            name: sha(folder / name)
            for name in (
                "requested-families.csv",
                "family-admissions.csv",
                "sample-plan.json",
            )
        },
    )
    write_json(receipt, result)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    for arg in ("study", "calibration", "v1", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--rf-unit", choices=("decimal", "percent"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare_fresh(
        args.study,
        args.calibration,
        args.v1,
        args.out,
        args.workers,
        rf_unit=args.rf_unit,
    )
