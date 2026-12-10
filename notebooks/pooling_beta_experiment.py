"""Compose a matched beta-information intervention screen from method owners.

The binary task concerns an extra injected component, not the unknown latent
N/O/V/B state of historical observations. Importing this helper performs no I/O.
"""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from hedging.evaluation.pooling import evaluate_pooling_screen
from hedging.evaluation.pooling_beta import summarize_beta_response
from hedging.features import FEATURE_COLUMNS as CAUSAL_COLUMNS
from hedging.features.methods.causal import build_features_dense
from hedging.features.methods.market_residual_features import (
    EVIDENCE_COLUMNS,
    build_evidence_features_dense,
)
from hedging.features.methods.peer_beta import (
    PeerBetaSettings,
    build_peer_beta_features,
)
from hedging.models.methods.state.hgb import HGBClassifier, fit_intervention_hgb
from hedging.paths import project_root
from hedging.reference.methods.ew import estimate_reference_dense

from fullstack_experiment import (
    EVIDENCE,
    FEATURES,
    FEATURE_COLUMNS,
    REFERENCE,
    write_json,
)
from pooling_experiment import PROTECTED, _load_panel, intervention_cases


OWN_COLUMNS = (*FEATURE_COLUMNS, "own_beta_change", "own_beta_change_se")
POOLED_COLUMNS = (
    *OWN_COLUMNS,
    "pooled_beta_change",
    "pooled_beta_change_se",
    "own_minus_peer_change",
)
BETA = PeerBetaSettings(
    fast_window=21,
    slow_window=126,
    min_slow=63,
    covariance_shrinkage=0.5,
    variance_floor=1e-12,
)
MODEL = HGBClassifier(
    max_leaf_nodes=7,
    max_iter=100,
    learning_rate=0.05,
    min_samples_leaf=40,
    l2_regularization=1.0,
    random_state=2026120731,
)
ROLE_DATES = {
    "training": ("2010-01-01", "2010-06-30"),
    "calibration": ("2010-07-01", "2010-12-31"),
    "development": ("2011-01-01", "2011-12-31"),
}
KEYS = ["focus_id", "block_id", "scenario", "sign"]


def joint_beta_protocol():
    """One declared candidate, with no search or evaluation-driven replacements."""
    return {
        "experiment_id": "partial-beta-pooling-intervention-screen-20261208-v1",
        "groups": "Reuse all 64 frozen focuses and their four peers from the first screen; fit ends 2009",
        "beta": asdict(BETA),
        "reference": asdict(REFERENCE),
        "own_features": asdict(FEATURES),
        "own_evidence": asdict(EVIDENCE),
        "hgb": asdict(MODEL),
        "feature_columns": {
            "single": list(OWN_COLUMNS),
            "pooled": list(POOLED_COLUMNS),
        },
        "roles": ROLE_DATES,
        "paths": {"warmup": 252, "window": 22},
        "blocks": "Full consecutive nonoverlapping 22-session windows starting at each role's first session; drop final partial window",
        "intervention": {"beta_shift": 0.2, "signs": [-1, 1], "shared_peers": 2},
        "training_task": "Binary indicator of an EXTRA focal beta intervention; baseline/peers-only=0, focal/shared=1",
        "training_weights": "Equal total mass for each of four scenarios; equal signs, paths and days within scenario on common support",
        "support": "Every method uses the same complete feature paths; retain all omitted and unavailable deliveries in audit",
        "coverage_meaning": "Both arms' own-beta statistics use group-common regression dates; single support is not stand-alone stock coverage",
        "threshold": "5% unmodified-background max-probability exceedance in 22 days; strict ceil(.95*(n+1)) order statistic",
        "inference": {
            "draws": 999,
            "seed": 2026120843,
            "unit": "synchronized full calendar blocks",
        },
        "response": "Endpoint22 estimate(intervention)-estimate(baseline) minus actual focal injection; not absolute true-beta error",
        "limits": [
            "Raw binary HGB outputs are not calibrated N/O/V/B probabilities.",
            "Unknown historical states; no O/V discrimination or hedge-performance claim.",
            "Working beta SE assumes temporally independent homoskedastic errors and plugs in covariance/heterogeneity.",
            "The fixed correlation-based groups need not share beta changes.",
            "2011 is adaptive development; intervals condition on models, thresholds and groups, with only 11 calendar blocks.",
            "No probability-temperature fit, beta expert refit or replay in this bounded screen.",
        ],
        "access": "2006--2011 only, plus bounded December2005 predecessor metadata; no2015--2025 records",
    }


def _frozen_groups(previous, output):
    previous = Path(previous)
    protocol = json.loads((previous / "protocol.json").read_text())
    frozen = json.loads((previous / "frozen-groups.json").read_text())
    members = pd.read_parquet(previous / "selected-memberships.parquet")
    if protocol["group_fit"]["last"] != "2009-12-31":
        raise ValueError("Require the previously frozen pre2010 groups")
    groups = np.asarray(frozen["groups"], dtype=int)
    shared = frozen["shared_positions"]
    if groups.shape != (64, 5) or len(np.unique(groups[:, 0])) != 64:
        raise ValueError("Retain all 64 frozen five-stock groups")
    for group in groups:
        row = members.loc[members.focus_id.eq(group[0])].sort_values("rank")
        if not np.array_equal(row.peer_id, group[1:]):
            raise ValueError("Frozen memberships and group arrays disagree")
    for name in ("protocol.json", "frozen-groups.json", "selected-memberships.parquet"):
        shutil.copy2(previous / name, output / f"previous-{name}")
    return groups, shared


def _role_features(market, stock, rf, groups, shared, output, role):
    first, last = ROLE_DATES[role]
    positions = np.flatnonzero((market.index >= first) & (market.index <= last))
    indices = stock.columns.get_indexer(groups.ravel()).reshape(groups.shape)
    if (indices < 0).any():
        raise ValueError("Frozen member missing from bounded panel")
    cases, shifts = intervention_cases(
        groups, shared, include_interventions=True, beta_shift=0.2
    )
    group_indices = [case["group_index"] for case in cases]
    frames, audits = [], []
    for number in range(len(positions) // 22):
        start = positions[number * 22]
        stop = start + 22
        x = market.iloc[start - 252 : stop].to_numpy()
        if len(x) != 274:
            raise ValueError("Need the declared initialization calendar")
        base = stock.iloc[start - 252 : stop].to_numpy()[:, indices].transpose(1, 2, 0)
        y = base[group_indices].copy()
        y[:, :, 252:] += shifts[:, :, None] * x[None, None, 252:]
        total = y + rf.iloc[start - 252 : stop].to_numpy()[None, None]
        invalid = np.any(np.isfinite(total) & (total < -1), axis=(1, 2))
        y[invalid] = np.nan
        x_batch = np.broadcast_to(x, (len(cases), len(x)))
        reference = estimate_reference_dense(
            x_batch, y[:, :1], REFERENCE, allow_missing=True
        )
        causal = build_features_dense(reference, FEATURES, allow_missing=True)[:, 0]
        evidence = build_evidence_features_dense(reference, EVIDENCE)[:, 0]
        joint = build_peer_beta_features(x_batch, y, BETA)
        frame = (
            pd.DataFrame(cases)
            .loc[pd.DataFrame(cases).index.repeat(22)]
            .reset_index(drop=True)
        )
        frame["block_id"] = str(market.index[start].date())
        frame["role"] = role
        frame["day"] = np.tile(np.arange(22), len(cases))
        frame["session"] = np.tile(market.index[start:stop], len(cases))
        for name in FEATURE_COLUMNS:
            values = (
                causal[..., CAUSAL_COLUMNS.index(name)]
                if name in CAUSAL_COLUMNS
                else evidence[..., EVIDENCE_COLUMNS.index(name)]
            )
            frame[name] = values[:, 252:].ravel()
        for name, values in joint.items():
            frame[name] = values[:, 252:].ravel()
        frame["focal_injection"] = np.repeat(shifts[:, 0], 22)
        frame["extra_focal_change"] = frame.scenario.isin(
            ["B_focal", "B_shared"]
        ).astype(int)
        # Role/scenario/sign/IDs/day/truth are never selected as predictors.
        frames.append(frame)
        audits.append(
            {
                "role": role,
                "block_id": frame.block_id.iloc[0],
                "last": str(market.index[stop - 1].date()),
                "cases": len(cases),
                "invalid_total_return_cases": int(invalid.sum()),
            }
        )
        print(
            f"{role} block {number + 1}/{len(positions) // 22}: {len(cases)} cases",
            flush=True,
        )
    result = pd.concat(frames, ignore_index=True)
    result.to_parquet(output / f"features-{role}.parquet", index=False)
    pd.DataFrame(audits).to_csv(output / f"blocks-{role}.csv", index=False)
    return result


def _support(rows, columns):
    finite = np.isfinite(rows[list(columns)].to_numpy(float)).all(axis=1)
    return (
        pd.Series(finite, index=rows.index)
        .groupby([rows[key] for key in KEYS])
        .transform("all")
    )


def _score_paths(rows, fit, columns):
    values = rows[list(columns)].to_numpy(float)
    available = np.isfinite(values).all(axis=1)
    scores = np.full(len(rows), np.nan)
    scores[available] = fit.predict(values[available])
    scored = rows[KEYS + ["day"]].assign(score=scores)
    wide = scored.pivot(index=KEYS, columns="day", values="score")
    if list(wide.columns) != list(range(22)):
        raise ValueError("Each delivered path must retain its full calendar")
    return wide.rename(columns={j: f"score_{j:02d}" for j in range(22)}).reset_index()


def run_joint_beta_diagnostic(*, inputs, input_manifest, study, previous, output):
    """Execute the stated two-fit diagnostic without tuning or later-year access."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    root = project_root()
    spec = joint_beta_protocol()
    write_json(output / "protocol.json", spec)
    protected = {
        name: sha256((root / "notebooks" / name).read_bytes()).hexdigest()
        for name in PROTECTED
    }
    sources = list((root / "src" / "hedging").rglob("*.py")) + [
        root / "notebooks" / name
        for name in (
            "pooling_beta_experiment.py",
            "pooling_experiment.py",
            "fullstack_experiment.py",
            "research-pooling.ipynb",
            "notebook_provenance.py",
        )
    ]
    hashes = {}
    for source in sources:
        relative = source.relative_to(root)
        hashes[str(relative)] = sha256(source.read_bytes()).hexdigest()
        target = output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    write_json(
        output / "provenance.json",
        {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.executable,
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "source_sha256": hashes,
            "protected_notebook_sha256": protected,
        },
    )
    market, stock, rf, audit = _load_panel(inputs, input_manifest, study)
    write_json(output / "bounded-input.json", audit)
    groups, shared = _frozen_groups(previous, output)
    frames = {
        role: _role_features(market, stock, rf, groups, shared, output, role)
        for role in ROLE_DATES
    }
    training = frames["training"]
    common = _support(training, POOLED_COLUMNS)
    retained = training.loc[common]
    if set(retained.scenario) != {"baseline", "B_focal", "B_shared", "B_peers_only"}:
        raise ValueError("Every training scenario requires common support")
    sign_count = retained.groupby("scenario").sign.transform("nunique").to_numpy()
    sign_rows = retained.groupby(["scenario", "sign"]).sign.transform("size").to_numpy()
    weights = 1.0 / (4 * sign_count * sign_rows)
    write_json(
        output / "training.json",
        {
            "planned_paths": len(training[KEYS].drop_duplicates()),
            "common_paths": len(retained[KEYS].drop_duplicates()),
            "retained_rows": len(retained),
            "scenario_rows": retained.groupby("scenario").size().to_dict(),
            "label_mass": {
                str(label): float(weights[retained.extra_focal_change.eq(label)].sum())
                for label in (0, 1)
            },
        },
    )
    scores = {role: [] for role in ("calibration", "development")}
    coverage = []
    for method, columns in (("single", OWN_COLUMNS), ("pooled", POOLED_COLUMNS)):
        fit = fit_intervention_hgb(
            retained[list(columns)].to_numpy(float),
            retained.extra_focal_change.to_numpy(),
            sample_weight=weights,
            settings=MODEL,
        )
        with (output / f"model-{method}.pickle").open("wb") as stream:
            pickle.dump(fit, stream)
        for role, rows in frames.items():
            own = _support(rows, columns)
            common = _support(rows, POOLED_COLUMNS)
            coverage.append(
                {
                    "role": role,
                    "method": method,
                    "planned_paths": len(rows[KEYS].drop_duplicates()),
                    "own_supported_paths": len(rows.loc[own, KEYS].drop_duplicates()),
                    "common_supported_paths": len(
                        rows.loc[common, KEYS].drop_duplicates()
                    ),
                }
            )
            if role != "training":
                scores[role].append(
                    _score_paths(rows, fit, columns).assign(method=method)
                )
    paired_scores = {
        role: pd.concat(parts, ignore_index=True) for role, parts in scores.items()
    }
    for role, rows in paired_scores.items():
        rows.to_parquet(output / f"scores-{role}.parquet", index=False)
    calibration = paired_scores["calibration"]
    tables = evaluate_pooling_screen(
        calibration.loc[calibration.scenario.eq("baseline")],
        paired_scores["development"],
        window=22,
        probability=0.05,
        draws=999,
        seed=2026120843,
    )
    tables["coverage"] = pd.DataFrame(coverage)
    response = summarize_beta_response(
        frames["development"], endpoint=21, draws=999, seed=2026120843
    )
    tables.update({f"response_{name}": table for name, table in response.items()})
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    after = {
        name: sha256((root / "notebooks" / name).read_bytes()).hexdigest()
        for name in PROTECTED
    }
    if after != protected:
        raise ValueError("A protected notebook changed")
    write_json(
        output / "completion.json",
        {
            "status": "complete",
            "protected_unchanged": True,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "scope": spec["limits"],
        },
    )
    return tables
