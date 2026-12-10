"""Bounded orchestration of the single-candidate peer-evidence diagnostic.

The historical panel retains unknown natural mechanisms. Additional beta-return
interventions are explicit experimental settings, not latent labels for history.
This module loads bounded inputs and calls reference, feature and evaluation
owners. Importing it does not read data, fit groups or run an experiment.
"""

from dataclasses import asdict
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from hedging.domain import PairSelection, TradingCalendar
from hedging.evaluation.pooling import evaluate_pooling_screen
from hedging.features.methods.market_residual_features import (
    build_evidence_features_dense,
)
from hedging.features.methods.peer_pooling import (
    PeerSettings,
    fit_peer_groups,
    pool_evidence,
)
from hedging.paths import project_root
from hedging.real_data import load_study_observations
from hedging.reference.methods.ew import estimate_reference_dense

from fullstack_experiment import (
    EVIDENCE,
    REFERENCE,
    REQUIRED_INPUTS,
    load_simulation_inputs,
    write_json,
)


PROTECTED = (
    "draft-report.ipynb",
    "empirical-research-brief.ipynb",
    "empirical-tail-diagnostics.ipynb",
    "extreme-return-followup.ipynb",
)
SELECTION = PairSelection(
    stock_terminal=False,
    stock_unknown=False,
    market_terminal=False,
    market_unknown=False,
)


def pooling_protocol():
    """The single configuration stated before opening evaluation observations."""
    return {
        "experiment_id": "peer-evidence-development-screen-20261208-v1",
        "seed": 2026120840,
        "group_fit": {
            "first": "2006-01-01",
            "last": "2009-12-31",
            "split": "2008-01-01",
            "n_peers": 4,
            "min_common": 252,
            "min_correlation": 0.2,
            "ranking": "signed Pearson correlation of pre-update EW residuals; stock ID breaks ties",
            "stability": "positive correlation in both subperiods; at least 126 pairs per subperiod",
            "joint_support": "at least 252 common observations across the entire selected group",
        },
        "sample": {
            "cohort": "original fixed 500-stock cohort",
            "max_focuses": 64,
            "selection": "uniform without replacement among training-eligible focuses; no replacement after evaluation",
        },
        "reference": asdict(REFERENCE),
        "evidence": asdict(EVIDENCE),
        "paths": {
            "warmup": 252,
            "window": 22,
            "calendar_blocks": "consecutive nonoverlapping full windows from first session of each year; discard final partial window",
        },
        "pool": {
            "own_weight": 0.5,
            "peer_weights": "equal",
            "missing": "require all frozen peers; no replacement or reweighting",
        },
        "intervention": {
            "beta_shift": 0.2,
            "signs": [-1, 1],
            "scenarios": ["baseline", "B_focal", "B_shared", "B_peers_only"],
            "shared_peers": "two peers uniformly selected per focus with a fixed seed before evaluation",
            "operation": "add sign*0.2*market_excess to the affected stock returns throughout the 22-day window",
            "invalid_total_return": "retain the planned record as unavailable for both methods; never clip or replace",
        },
        "calibration": {
            "year": 2010,
            "background_path_exceedance_target": 0.05,
            "rule": "strict > ceil(.95*(n+1)) order statistic of max absolute evidence on paired complete paths",
        },
        "development": {
            "year": 2011,
            "interpretation": "adaptive development, not an independent holdout",
        },
        "inference": {
            "draws": 999,
            "seed": 2026120841,
            "unit": "common calendar block, keeping all stocks and variants together",
            "conditional_on": "frozen thresholds, selected stocks and peer groups",
        },
        "limits": [
            "Unmodified history means no additional intervention, not a known N state.",
            "The extra intervention is known, the historical true beta is not.",
            "One 2011 market year provides few independent date blocks.",
            "No O/V extension, HGB refit, beta RMSE or economic hedge claim in this screen.",
            "Warm-up starts empty 252 sessions before each block; both methods use the same history.",
        ],
        "access": "2006--2011 observations only, with bounded December 2005 predecessor dates; 2015--2025 unused",
    }


def _seed(master, *parts):
    return int.from_bytes(
        sha256(json.dumps([master, *parts]).encode()).digest()[:8], "big"
    )


def _load_panel(inputs, verified_path, study):
    verified = json.loads(Path(verified_path).read_text())
    if pd.Timestamp(verified["market_end"]) > pd.Timestamp("2011-12-31"):
        raise ValueError("The supplied input manifest extends beyond 2011")
    for name in REQUIRED_INPUTS:
        actual = sha256((Path(inputs) / name).read_bytes()).hexdigest()
        if actual != verified["files"][name]:
            raise ValueError(
                f"Input changed since its development-only verification: {name}"
            )
    _, _, market = load_simulation_inputs(inputs, verified)
    study = Path(study)
    preceding = pd.read_parquet(
        study / "daily",
        columns=["permno", "dlycaldt"],
        filters=[
            ("dlycaldt", ">=", date(2005, 12, 1)),
            ("dlycaldt", "<", date(2006, 1, 1)),
            ("permno", "=", 84398),
        ],
    )
    dates = pd.to_datetime(preceding.dlycaldt)
    if (
        dates.empty
        or not dates.between("2005-12-01", "2005-12-31").all()
        or not preceding.permno.eq(84398).all()
    ):
        raise ValueError("Invalid bounded market predecessor metadata")
    calendar = TradingCalendar(market.index, previous_session=dates.max())
    prepared = load_study_observations(study, calendar=calendar, rf_unit="decimal")
    history = prepared.history
    if len(history.series_ids) != 500 or history.market_id != 84398:
        raise ValueError("Retain the original fixed 500-stock cohort and SPY")
    facts = history.at_session_closes()
    if not facts.session.between("2006-01-01", "2011-12-31").all():
        raise ValueError("Bounded data loader returned an out-of-scope observation")
    x = (
        facts.drop_duplicates("session")
        .set_index("session")
        .market_excess.reindex(market.index)
    )
    if not np.allclose(x, market, atol=1e-12, rtol=1e-12):
        raise ValueError("Bounded historical and frozen market inputs disagree")
    selected = facts.assign(
        stock_excess=facts.stock_excess.where(SELECTION.mask(facts))
    )
    stock = selected.pivot(
        index="session", columns="series_id", values="stock_excess"
    ).reindex(market.index)
    total_market = (
        prepared.market_facts.drop_duplicates("session")
        .set_index("session")
        .market_total_return.reindex(market.index)
    )
    rf = total_market - market
    if not np.isfinite(rf).all():
        raise ValueError("Need a finite dated risk-free return for physical checks")
    digest = sha256(
        pd.util.hash_pandas_object(facts, index=True).to_numpy(dtype="<u8").tobytes()
    ).hexdigest()
    return (
        market,
        stock,
        rf,
        {
            "source_id": digest,
            "first": str(market.index[0]),
            "last": str(market.index[-1]),
            "stocks": len(stock.columns),
            "input_files": verified["files"],
        },
    )


def _freeze_groups(market, stock, output, spec):
    dates = stock.index[
        (stock.index >= spec["group_fit"]["first"])
        & (stock.index <= spec["group_fit"]["last"])
    ]
    reference = estimate_reference_dense(
        market.loc[dates].to_numpy()[None],
        stock.loc[dates].to_numpy().T[None],
        REFERENCE,
        allow_missing=True,
    )
    residual = pd.DataFrame(
        reference["residual"][0].T, index=dates, columns=stock.columns
    )
    settings = PeerSettings(
        **{
            key: spec["group_fit"][key]
            for key in ("n_peers", "min_common", "min_correlation")
        }
    )
    members, audit = fit_peer_groups(
        residual,
        training_end=spec["group_fit"]["last"],
        split_date=spec["group_fit"]["split"],
        settings=settings,
    )
    audit.to_parquet(output / "group-eligibility.parquet", index=False)
    members.to_parquet(output / "all-memberships.parquet", index=False)
    eligible = np.sort(members.focus_id.unique())
    if not len(eligible):
        raise ValueError(
            "No eligible groups; preserve audit without changing prespecified rules"
        )
    rng = np.random.default_rng(spec["seed"])
    focuses = np.sort(
        rng.choice(
            eligible,
            size=min(len(eligible), spec["sample"]["max_focuses"]),
            replace=False,
        )
    )
    selected = members.loc[members.focus_id.isin(focuses)].copy()
    selected.to_parquet(output / "selected-memberships.parquet", index=False)
    groups, shared = [], []
    for focus in focuses:
        peers = (
            selected.loc[selected.focus_id.eq(focus)]
            .sort_values("rank")
            .peer_id.to_list()
        )
        if len(peers) != spec["group_fit"]["n_peers"]:
            raise ValueError("The frozen group does not contain every requested peer")
        groups.append([int(focus), *map(int, peers)])
        rng = np.random.default_rng(_seed(spec["seed"], "shared-peers", int(focus)))
        shared.append(
            sorted(
                map(
                    int, rng.choice(np.arange(1, len(peers) + 1), size=2, replace=False)
                )
            )
        )
    write_json(
        output / "frozen-groups.json",
        {
            "groups": groups,
            "shared_positions": shared,
            "eligible_focuses": len(eligible),
        },
    )
    return np.asarray(groups), shared


def intervention_cases(groups, shared_positions, *, include_interventions, beta_shift):
    """Assemble the announced scenario settings, independent of observed outcomes."""
    cases, shifts = [], []
    for group_index, members in enumerate(groups):
        settings = [("baseline", 0, [])]
        if include_interventions:
            for scenario, affected in (
                ("B_focal", [0]),
                ("B_shared", [0, *shared_positions[group_index]]),
                ("B_peers_only", shared_positions[group_index]),
            ):
                settings.extend((scenario, sign, affected) for sign in (-1, 1))
        for scenario, sign, affected in settings:
            row = np.zeros(len(members))
            row[affected] = sign * beta_shift
            shifts.append(row)
            cases.append(
                {
                    "focus_id": int(members[0]),
                    "group_index": group_index,
                    "scenario": scenario,
                    "sign": sign,
                }
            )
    return cases, np.asarray(shifts)


def _year_paths(
    market, stock, rf, groups, shared, output, spec, *, year, interventions
):
    warmup, window = spec["paths"]["warmup"], spec["paths"]["window"]
    positions = np.flatnonzero(market.index.year == year)
    if len(positions) < window or not np.array_equal(
        positions, np.arange(positions[0], positions[-1] + 1)
    ):
        raise ValueError("Need a complete ordered scoring-year calendar")
    indices = stock.columns.get_indexer(groups.ravel()).reshape(groups.shape)
    if (indices < 0).any():
        raise ValueError("A frozen member is missing from the bounded panel")
    cases, shifts = intervention_cases(
        groups,
        shared,
        include_interventions=interventions,
        beta_shift=spec["intervention"]["beta_shift"],
    )
    group_indices = [case["group_index"] for case in cases]
    records, audit = [], []
    for number in range(len(positions) // window):
        start = positions[number * window]
        if start < warmup:
            raise ValueError("Insufficient permitted initialization history")
        stop = start + window
        sessions = market.index[start - warmup : stop]
        x = market.iloc[start - warmup : stop].to_numpy()
        base = (
            stock.iloc[start - warmup : stop].to_numpy()[:, indices].transpose(1, 2, 0)
        )
        y = base[group_indices].copy()
        # Actual intervention arrays, shared by the single and pooled methods.
        y[:, :, warmup:] += shifts[:, :, None] * x[None, None, warmup:]
        total = y + rf.iloc[start - warmup : stop].to_numpy()[None, None]
        invalid = np.any(np.isfinite(total) & (total < -1), axis=(1, 2))
        y[invalid] = np.nan
        references = estimate_reference_dense(
            np.broadcast_to(x, (len(cases), len(x))), y, REFERENCE, allow_missing=True
        )
        evidence = build_evidence_features_dense(references, EVIDENCE)[..., 0]
        pooled = pool_evidence(evidence, own_weight=spec["pool"]["own_weight"])
        block_id = str(market.index[start].date())
        for method, values in (("single", pooled["own"]), ("pooled", pooled["pooled"])):
            for i, case in enumerate(cases):
                row = {**case, "method": method, "block_id": block_id}
                row.update(
                    {
                        f"score_{j:02d}": float(v)
                        for j, v in enumerate(values[i, warmup:])
                    }
                )
                records.append(row)
        audit.append(
            {
                "block_id": block_id,
                "last": str(sessions[-1].date()),
                "cases": len(cases),
                "invalid_total_return_cases": int(invalid.sum()),
            }
        )
        print(
            f"{year} block {number + 1}/{len(positions) // window}: {len(cases)} paired cases",
            flush=True,
        )
    result = pd.DataFrame(records)
    result.to_parquet(output / f"scores-{year}.parquet", index=False)
    pd.DataFrame(audit).to_csv(output / f"blocks-{year}.csv", index=False)
    return result


def run_pooling_diagnostic(*, inputs, input_manifest, study, output):
    """Execute the frozen small screen; all private outputs stay in output."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    spec = pooling_protocol()
    write_json(output / "protocol.json", spec)
    root = project_root()
    sources = list((root / "src" / "hedging").rglob("*.py")) + [
        root / "notebooks" / name
        for name in (
            "pooling_experiment.py",
            "research-pooling.ipynb",
            "fullstack_experiment.py",
            "notebook_provenance.py",
        )
    ]
    hashes = {}
    for source in sources:
        relative = source.relative_to(root)
        hashes[str(relative)] = sha256(source.read_bytes()).hexdigest()
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    protected = {
        name: sha256((root / "notebooks" / name).read_bytes()).hexdigest()
        for name in PROTECTED
    }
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
            "access": spec["access"],
        },
    )
    market, stock, rf, source_audit = _load_panel(inputs, input_manifest, study)
    write_json(output / "bounded-input.json", source_audit)
    groups, shared = _freeze_groups(market, stock, output, spec)
    print(
        f"Frozen {len(groups)} focuses with {groups.shape[1] - 1} peers each",
        flush=True,
    )
    calibration = _year_paths(
        market, stock, rf, groups, shared, output, spec, year=2010, interventions=False
    )
    development = _year_paths(
        market, stock, rf, groups, shared, output, spec, year=2011, interventions=True
    )
    tables = evaluate_pooling_screen(
        calibration,
        development,
        window=spec["paths"]["window"],
        probability=spec["calibration"]["background_path_exceedance_target"],
        draws=spec["inference"]["draws"],
        seed=spec["inference"]["seed"],
    )
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    after = {
        name: sha256((root / "notebooks" / name).read_bytes()).hexdigest()
        for name in PROTECTED
    }
    if after != protected:
        raise ValueError("A protected notebook changed during the diagnostic")
    write_json(
        output / "completion.json",
        {
            "status": "complete",
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "focuses": len(groups),
            "protected_unchanged": True,
            "scope": spec["limits"],
        },
    )
    return tables
