"""Freeze the two Step 8 development model banks, then score disjoint simulation families."""

import argparse
from dataclasses import replace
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

from hedging.domain import MECHANISMS
from hedging.models import Experiment, Forecasts
from hedging.models.api import forecast_grid, observable_matrix
from hedging.models.combination import combine_forecasts
from hedging.models.prior_adjustment import adjust_prior
from hedging.models.training import prepare_population
from hedging.models.methods.calibration.temperature import fit_temperature
from hedging.models.methods.conditional_beta import fit_experts
from hedging.models.methods.regressors.ridge import RidgeRegressor
from hedging.models.methods.state import fit_classifier
from hedging.models.methods.step8_learning.estimators import (
    StudyClassifier,
    StudyRegressor,
)
from step8_sample_delivery import load_sample_population_inputs, ROLES

from hedging.features.methods.step8 import (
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


def assemble_simulation_role(root, role, flat, full, feature_spec_id):
    """Admit native supervised records, validating the matching dated diagnostic rows."""
    plan, batches, windows = load_sample_population_inputs(root, role)
    first = batches[0]
    experiment = Experiment(
        "fixed-market-step8-learning-v1",
        plan.plan_id,
        first.dgp_id,
        first.dgp_version,
        feature_spec_id,
        "common-complete-ordinary-v1",
    )
    keys = ["series_id", "session"]
    auxiliary = flat.set_index(keys, verify_integrity=True)
    values = observable_matrix(flat, full, feature_columns=full)
    admitted = np.isfinite(values).all(axis=1) & np.isfinite(
        flat.beta_before.to_numpy(float)
    )
    weights = auxiliary.base_weight.where(admitted, 0.0)
    population = prepare_population(
        batches,
        plan=plan,
        experiment=experiment,
        role=ROLES[role],
        windows=windows,
        weights=weights,
        path_ids=tuple(windows),
        feature_columns=full,
    )
    published = population.features.set_index(keys)
    if (
        len(published) != len(auxiliary)
        or not auxiliary.index.isin(published.index).all()
    ):
        raise ValueError(
            "Diagnostic rows do not match the public supervised decision window"
        )
    aligned = published.reindex(auxiliary.index)
    if not np.array_equal(aligned[list(full)].to_numpy(float), values, equal_nan=True):
        raise ValueError("Saved diagnostics and stamped public predictors differ")
    targets = population.targets.set_index(keys).reindex(auxiliary.index)
    if (
        not targets.class_available.all()
        or not targets.mechanism.equals(auxiliary.mechanism)
        or not targets.family_id.equals(auxiliary.family_id)
    ):
        raise ValueError("Family or state on diagnostic and supervised tapes differs")
    result = flat.copy()
    for h in (2, 3):
        level = targets[f"future_beta_{h}"].to_numpy(dtype=float)
        if not np.array_equal(
            result[f"true_beta_h{h}"].to_numpy(dtype=float), level, equal_nan=True
        ):
            raise ValueError("Horizon target differs from public sample delivery")
        result[f"true_beta_h{h}"] = level
    return plan, population, result


class SharedFits:
    """Use the team's fitted classifier, conditional experts and calibration lifecycle."""

    ridge_factory = RidgeRegressor

    def __init__(self, plan, populations):
        self.plan = plan
        self.train = populations["training"]
        self.cal = populations["calibration"]
        self.experiment = self.train.experiment
        self.population_ids = {
            role: item.population_id for role, item in populations.items()
        }
        if any(p.experiment != self.experiment for p in populations.values()):
            raise ValueError(
                "Model roles require the same frozen sample plan and experiment"
            )

    def classifier(self, group, cols, name, setting, seed):
        algorithm = StudyClassifier(name, setting, seed)
        fitted = fit_classifier(
            self.train,
            algorithm=algorithm,
            predictors=cols,
            model_id=f"step8/{group}/{name}/{setting}",
        )
        return fitted, algorithm.estimator

    def experts(self, group, cols, name, setting, seed):
        algorithms = {
            (h, state): StudyRegressor(name, setting, seed, RidgeRegressor)
            for h in (2, 3)
            for state in MECHANISMS
        }
        fitted = fit_experts(
            self.train,
            algorithm=algorithms,
            predictors=cols,
            model_id=f"step8/{group}/{name}/{setting}",
        )
        heads = {
            h: tuple(algorithms[h, state].estimator for state in MECHANISMS)
            for h in (2, 3)
        }
        return fitted, heads

    def calibrate(self, classifier, frozen_temperature):
        raw = (classifier.predict(signals) for signals in self.cal.signals())
        fitted = fit_temperature(
            self.cal,
            raw,
            training=self.train,
            training_rows=classifier.admitted,
            plan=self.plan,
            calibrator_id=f"{classifier.model_id}/temperature",
            temperature_bounds=(0.25, 4.0),
            alignment="class_reweight",
        )
        # Keep Step 8's specified bounded optimizer (xatol=1e-6); the shared fit
        # also considers endpoints and 1. Both use the same NLL, labels and prior.
        return replace(fitted, temperature=frozen_temperature)


def _fit_one(job):
    name, root, out, groups, feature_spec_id, seed = job
    manifests = _manifest(root)
    data, inputs, populations = [], {}, {}
    for role in ("training", "tuning", "calibration"):
        f, inputs[role] = _role_frame(root, role, *manifests, _columns(groups))
        plan, populations[role], f = assemble_simulation_role(
            root, role, f, groups["full"], feature_spec_id
        )
        data.append(f)
    suite = fit_suite(
        *data,
        feature_groups=groups,
        target_prior=TARGETS[name],
        native=SharedFits(plan, populations),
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
    receipt = dict(
        model_sha256=digest(target),
        selection=metadata,
        population_ids=suite.population_ids,
    )
    return name, receipt, inputs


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
                "sample-plan.json",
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


def posterior_for(suite, signals, *, target_prior_id, group="full"):
    """Calibrate the selected classifier and shift its named state masses to the study prior."""
    bank = suite.groups[group]
    name = bank.best_classifier
    raw = bank.fitted_classifiers[name].predict(signals)
    calibrated = bank.calibrators[name].apply(raw)
    return adjust_prior(
        calibrated,
        target_prior=dict(zip(MECHANISMS, bank.target, strict=True)),
        target_prior_id=target_prior_id,
    )


def forecast_records(
    suite, signals, *, target_prior_id, group="full", include_direct=True
):
    """Publish unclipped h=2,3 forecasts on the caller's bound source and clock."""
    bank = suite.groups[group]
    masses = posterior_for(suite, signals, target_prior_id=target_prior_id, group=group)
    experts = bank.fitted_experts[bank.best_expert].predict(signals)
    results = {
        "mixture": combine_forecasts(
            masses,
            experts,
            method_id=(
                f"{target_prior_id}_mixture"
                if group == "full"
                else f"{target_prior_id}_mixture_{group}"
            ),
        )
    }
    if include_direct:
        x = observable_matrix(
            signals.rows, bank.columns, feature_columns=signals.feature_columns
        )
        anchor = signals.reference_beta.to_numpy(dtype=float)
        grid = forecast_grid(signals)
        keys = ["series_id", "session"]
        index = pd.MultiIndex.from_frame(signals.rows[keys])
        pos = index.get_indexer(
            pd.MultiIndex.from_frame(grid[["series_id", "signal_session"]])
        )
        ok = np.isfinite(x).all(axis=1) & np.isfinite(anchor)
        grid.loc[grid.status.eq("available") & ~ok[pos], "status"] = (
            "missing_features_or_reference"
        )
        for n, heads in bank.direct.items():
            rows = grid.copy()
            rows["beta_level"] = np.nan
            for h, model in heads.items():
                mask = (rows.status.eq("available") & rows.horizon.eq(h)).to_numpy()
                if mask.any():
                    q = pos[mask]
                    rows.loc[mask, "beta_level"] = anchor[q] + model.predict(x[q])
            method = f"direct_{n}"
            results[method] = Forecasts(
                signals,
                suite.experiment,
                f"{target_prior_id}_{method}",
                rows,
                {
                    "training_population_id": suite.population_ids["training"],
                    "target_prior_id": target_prior_id,
                    "prediction": "prior-beta-plus-pooled-correction",
                    "target_prior": dict(zip(MECHANISMS, bank.target, strict=True)),
                },
            )
    return results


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
    _, public_test, test = assemble_simulation_role(
        root, "test", test, groups["full"], freeze["feature_spec_id"]
    )
    if any(suite.experiment != public_test.experiment for suite in suites.values()):
        raise ValueError("Evaluation uses a different experiment or plan")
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
