"""Freeze the two Step 8 development model banks, then score disjoint simulation families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import subprocess
import tempfile

import numpy as np
import pandas as pd

from hedging.models.methods.step8_features import (
    BASE_FEATURES,
    BO_FEATURES,
    BV_FEATURES,
    FEATURE_SPEC_ID,
)
from hedging.models.methods.step8_learning import fit_suite
from hedging.models.methods.step8_learning.populations import align_weights

TARGETS = {
    "primary": dict.fromkeys("NOVB", 0.25),
    "sensitivity": dict(zip("NOVB", (0.4, 0.25, 0.25, 0.1), strict=True)),
}
SEED = 52940835
FEATURE_GROUPS = {
    "base": tuple(BASE_FEATURES),
    "bo": tuple(dict.fromkeys((*BASE_FEATURES, *BO_FEATURES))),
    "bv": tuple(dict.fromkeys((*BASE_FEATURES, *BV_FEATURES))),
    "full": tuple(dict.fromkeys((*BASE_FEATURES, *BO_FEATURES, *BV_FEATURES))),
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_file(target):
    """Readers can only see a complete fit or a complete provenance record."""
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        yield temp
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def write_json(target, payload):
    with atomic_file(target) as temp:
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _role_frame(root, role, admissions, requested, stock_roles, columns):
    # Only the data producer's admitted fixed-market families can enter the fit.
    expected = set(requested.loc[requested.role.eq(role), "family"])
    accepted = admissions.loc[admissions.family.isin(expected) & admissions.accepted]
    files = sorted((root / role).glob("*.parquet"))
    if not files or {p.stem for p in files} != set(accepted.family):
        raise ValueError(f"Delivered {role} files differ from admitted families")
    hashes = accepted.set_index("family").sha256.to_dict()
    stocks = requested.set_index("family").stock.to_dict()
    frames = []
    for path in files:
        if digest(path) != hashes[path.stem]:
            raise ValueError(f"Changed generated family in {role}: {path.stem}")
        frame = pd.read_parquet(
            path,
            columns=columns,
            filters=[
                ("variant", "==", "ordinary"),
                ("supervised", "==", True),
                ("session", ">=", pd.Timestamp("2006-01-01")),
                ("session", "<", pd.Timestamp("2015-01-01")),
            ],
        )
        if (
            frame.empty
            or not frame.family_id.eq(path.stem).all()
            or not frame.stock_id.eq(stocks[path.stem]).all()
            or stock_roles.loc[stocks[path.stem]] != role
        ):
            raise ValueError(f"Invalid stock/family role assignment in {path.stem}")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), hashes


def _manifest(root):
    admissions = pd.read_csv(root / "family-admissions.csv")
    requested = pd.read_csv(root / "requested-families.csv")
    stocks = pd.read_csv(root / "stock-splits.csv")
    if (
        requested.family.duplicated().any()
        or admissions.family.duplicated().any()
        or set(requested.family) != set(admissions.family)
    ):
        raise ValueError("Incomplete or duplicate family roster")
    key = "stock_id" if "stock_id" in stocks else "stock"
    if stocks[key].duplicated().any():
        raise ValueError("Stock assigned more than once")
    return admissions, requested, stocks.set_index(key).role


def _columns(groups):
    return list(
        dict.fromkeys(
            [
                "series_id",
                "session",
                "mechanism",
                "stock_id",
                "family_id",
                "innovation_group_id",
                "supervised",
                "variant",
                "base_weight",
                "beta_before",
                "true_beta_h2",
                "true_beta_h3",
                "is_extreme",
                *groups["full"],
            ]
        )
    )


def _fit_one(job):
    name, root, out, groups, feature_spec_id, seed = job
    manifests = _manifest(root)
    data, inputs = [], {}
    for role in ("training", "tuning", "calibration"):
        f, inputs[role] = _role_frame(root, role, *manifests, _columns(groups))
        data.append(f)
    suite = fit_suite(
        *data,
        feature_groups=groups,
        target_prior=TARGETS[name],
        seed=seed,
        feature_spec_id=feature_spec_id,
    )
    target = out / f"{name}.pickle"
    with atomic_file(target) as temp, temp.open("wb") as stream:
        pickle.dump(suite, stream, protocol=pickle.HIGHEST_PROTOCOL)
    metadata = {}
    for group, bank in suite.groups.items():
        metadata[group] = dict(
            classifier=bank.best_classifier,
            expert=bank.best_expert,
            selected_settings={
                f"{k}/{model}": v for (k, model), v in bank.settings.items()
            },
            temperatures=bank.temperatures,
            target_prior=TARGETS[name],
            predictors=bank.columns,
        )
    return (name, dict(model_sha256=digest(target), selection=metadata), inputs)


def fit_and_freeze(
    input_dir,
    output_dir,
    feature_groups=None,
    feature_spec_id=FEATURE_SPEC_ID,
    seed=SEED,
    *,
    workers=1,
):
    root, out = Path(input_dir), Path(output_dir)
    groups = FEATURE_GROUPS if feature_groups is None else feature_groups
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model-freeze.json").exists():
        raise FileExistsError(
            "Existing model freeze: score it or choose a new output directory"
        )
    tasks = [(n, root, out, groups, feature_spec_id, seed) for n in TARGETS]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(2, workers)) as pool:
            results = list(pool.map(_fit_one, tasks))
    else:
        results = [_fit_one(task) for task in tasks]
    if results[0][2] != results[1][2]:
        raise ValueError("Prior comparisons used different role files")
    checkout = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__).resolve(),
        *sorted((checkout / "src/hedging/models/methods/step8_learning").glob("*.py")),
    ]
    freeze = dict(
        feature_spec_id=feature_spec_id,
        seed=seed,
        targets=TARGETS,
        candidate_priors="Prespecified scenario priors on the admitted decision windows.",
        source_prior="Class mass after predictor admission and effective training or calibration weights.",
        admission="Ordinary paired families on the common finite full-feature supervised grid.",
        calibration="Independent temperature scaling; class-only alignment to measured training prior.",
        adjustment="Saerens, Latinne & Decaestecker (2002), Eq. 4, with prespecified target.",
        selection="Raw source-weighted tuning log loss for A; target-weighted oracle beta correction MSE averaged across h=2,3 for B and target-weighted pooled MSE for direct models.",
        feature_ablation="Fix full-feature winners and hyperparameters, independently refit each feature group on the same common training windows and recalibrate.",
        source_hashes={p.relative_to(checkout).as_posix(): digest(p) for p in sources},
        git_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
        ).strip(),
        versions={
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "pandas", "scikit-learn")
        },
        models={name: settings for name, settings, _ in results},
        input_family_hashes=results[0][2],
        roster_hashes={
            n: digest(root / n)
            for n in (
                "stock-splits.csv",
                "requested-families.csv",
                "family-admissions.csv",
            )
        },
    )
    write_json(out / "model-freeze.json", freeze)
    return out


def load_suites(output_dir):
    """Load only locally trusted, digest-checked model files."""
    root = Path(output_dir)
    freeze = json.loads((root / "model-freeze.json").read_text())
    suites = {}
    for name, item in freeze["models"].items():
        path = root / f"{name}.pickle"
        if digest(path) != item["model_sha256"]:
            raise ValueError(f"Model file differs from freeze: {name}")
        with path.open("rb") as f:
            suites[name] = pickle.load(f)
    return suites


def deploy(suites, frame, *, include_ablations=True):
    """Return aligned observable-only forecasts with fit-prior, method and horizon in their names."""
    cols = []
    for prior_name, suite in suites.items():
        cols.append(suite.predict(frame).add_prefix(f"{prior_name}_"))
        if include_ablations:
            for group in suite.groups:
                if group == "full":
                    continue
                subset = suite.predict(frame, group=group, include_direct=False)
                f = subset[["mixture_h2", "mixture_h3"]].copy()
                f.columns = [f"{prior_name}_mixture_{group}_h{h}" for h in (2, 3)]
                cols.append(f)
    return pd.concat(cols, axis=1)


def _paired_statistics(suite, test):
    """Retain sufficient statistics for paired stock/family inference conditional on fixed SPY."""
    keys = ["stock_id", "family_id", "session", "mechanism"]
    x = test.loc[:, suite.common_columns].to_numpy(dtype=float)
    frame = test.loc[np.isfinite(x).all(axis=1)].copy()
    p = suite.predict(frame)
    target = suite.groups["full"].target
    labels = pd.Categorical(frame.mechanism, categories=list("NOVB")).codes
    pieces = []
    for h in (2, 3):
        true = frame[f"true_beta_h{h}"].to_numpy()
        market, stock = (
            frame[f"{s}_excess_h{h}"].to_numpy() for s in ("market", "stock")
        )
        keep = (
            np.isfinite(true)
            & np.isfinite(market)
            & np.isfinite(stock)
            & p[f"mixture_h{h}"].notna()
        )
        f = frame.loc[keep, keys].copy()
        w = align_weights(
            labels[keep], frame.loc[keep, "base_weight"].to_numpy(), target
        )
        for method in ("mixture", "direct_ridge", "direct_gbdt", "direct_gbdt_budget"):
            beta = p.loc[keep, f"{method}_h{h}"].to_numpy()
            f["weight"] = w
            f["beta_sse"] = w * (beta - true[keep]) ** 2
            f["hedge_sse"] = w * (stock[keep] - beta * market[keep]) ** 2
            f["unhedged_sse"] = w * stock[keep] ** 2
            f["one"] = 1
            result = f.groupby(["stock_id", "family_id", "mechanism"], sort=False).agg(
                n=("one", "sum"),
                weight=("weight", "sum"),
                beta_sse=("beta_sse", "sum"),
                hedge_sse=("hedge_sse", "sum"),
                unhedged_sse=("unhedged_sse", "sum"),
            )
            pieces.append(result.reset_index().assign(horizon=h, method=method))
    return pd.concat(pieces, ignore_index=True)


def score_frozen(input_dir, output_dir):
    root, out = Path(input_dir), Path(output_dir)
    suites = load_suites(out)
    freeze = json.loads((out / "model-freeze.json").read_text())
    if any(digest(root / n) != v for n, v in freeze["roster_hashes"].items()):
        raise ValueError("Current roster differs from the model freeze")
    extra = [f"{s}_excess_h{h}" for h in (2, 3) for s in ("stock", "market")]
    groups = {"full": next(iter(suites.values())).common_columns}
    test, hashes = _role_frame(
        root, "test", *_manifest(root), [*_columns(groups), *extra]
    )
    store = {}
    for name, suite in suites.items():
        reports = suite.evaluate(test)
        reports["family_losses"] = _paired_statistics(suite, test)
        for k, frame in reports.items():
            store.setdefault(k, []).append(frame.assign(prior_name=name))
    outputs = {}
    for table, values in store.items():
        path = out / f"{table}.csv"
        with atomic_file(path) as temp:
            pd.concat(values, ignore_index=True).to_csv(temp, index=False)
        outputs[path.name] = digest(path)
    write_json(
        out / "independent-scoring.json",
        dict(
            freeze=digest(out / "model-freeze.json"),
            test_family_hashes=hashes,
            outputs=outputs,
        ),
    )
    return out


def run_model_experiment(
    input_dir,
    output_dir,
    feature_groups=None,
    feature_spec_id=FEATURE_SPEC_ID,
    seed=SEED,
    *,
    workers=1,
):
    fit_and_freeze(
        input_dir, output_dir, feature_groups, feature_spec_id, seed, workers=workers
    )
    return score_frozen(input_dir, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=("both", "fit", "score"), default="both")
    args = parser.parse_args()
    if args.stage in ("fit", "both"):
        fit_and_freeze(args.input_dir, args.output_dir, workers=args.workers)
    if args.stage in ("score", "both"):
        score_frozen(args.input_dir, args.output_dir)
