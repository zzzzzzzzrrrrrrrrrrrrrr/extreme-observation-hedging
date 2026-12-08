"""Prepare the frozen fixed-market families and bounded real replay inputs for Step 8."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from hedging.domain import PairSelection, TradingCalendar
from step8_observables import features_from_reference
from step8_sample_delivery import (
    freeze_plan,
    load_sample_plan,
    samples_for,
    sha,
    verified,
)
from hedging.real_data.step8_study import FIRST, TRAIN_END, stock_batch, study_design
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference
from hedging.reference.methods.ew_math import ew_slope
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.fixed_market import (
    FixedMarketFamily,
    OnsetCollision,
    load_frozen_law,
)


SEED = 52940835
ROLE_YEARS = {
    "training": (2006, 2008),
    "tuning": (2009, 2010),
    "calibration": (2011, 2012),
    "test": (2013, 2014),
}
PRE, SIGNALS, TAIL = 252, 80, 6
SIZE = PRE + SIGNALS + TAIL
SLOW_SPEEDS = (5, 10, 20, 42, 63, 90, 126, 189, 252, 378, 504, 756)
IDS = {"N": 18, "O": 64, "V": 37, "B": 91}


def load_inputs(study, calibration, *, rf_unit=None):
    """Load the Step 7 law and its training design, then verify the development study."""
    bundle = Path(calibration)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (manifest["training_start"], manifest["training_end"]) != (
        str(FIRST),
        str(TRAIN_END),
    ):
        raise ValueError("Expected the Step 7 2006–2009 training bundle")
    law = load_frozen_law(
        **{k: bundle / v for k, v in manifest["files"].items()},
        expected_sha256=manifest["law"],
    )
    design = manifest["design_files"]
    anchor_name = "training-anchors.parquet"
    market_name = "training-market.parquet"
    anchors = pd.read_parquet(verified(bundle / anchor_name, design[anchor_name]))
    trained_market = (
        pd.read_parquet(verified(bundle / market_name, design[market_name]))
        .set_index("session")
        .market_excess
    )
    inputs = study_design(study, manifest["source"], rf_unit=rf_unit)
    cohort, market = inputs["cohort"], inputs["market"]
    if (
        anchors.empty
        or anchors.duplicated(["series_id", "session"]).any()
        or not anchors.series_id.isin(cohort.permno).all()
        or not anchors.session.isin(trained_market.index).all()
        or not (
            np.isfinite(anchors.residual_sd)
            & anchors.residual_sd.gt(0)
            & np.isfinite(anchors.beta_after)
        ).all()
    ):
        raise ValueError("Invalid Step 7 training anchors")
    train = market.loc[: str(TRAIN_END)]
    if not train.index.equals(trained_market.index) or not np.array_equal(
        train.to_numpy(), trained_market.to_numpy()
    ):
        raise ValueError(
            "Development SPY training slice differs from the Step 7 market"
        )
    blocks = [tuple(map(int, g)) for g in np.array_split(cohort.permno.to_numpy(), 10)]
    inputs.update(
        law=law,
        anchors=anchors,
        settings=ReferenceSettings(**manifest["reference"]),
        energy_cut=float(train.pow(2).rolling(5).sum().median()),
        real=sorted(blocks, key=lambda group: f"real-input-{group[0]}.parquet"),
    )
    return inputs


@dataclass(frozen=True)
class Draw:
    role: str
    family: str
    stock: int
    seed: int
    start: int
    onset: int
    beta: float
    scale: float
    anchor_date: str
    quintile: int


def roster(inputs):
    rng = np.random.default_rng(SEED)
    anchors = inputs["anchors"]
    membership = inputs["cohort"].set_index("permno").size_quintile
    pool = membership.loc[sorted(anchors.series_id.unique())]
    by_stock = {
        sid: g.sort_values("session") for sid, g in anchors.groupby("series_id")
    }
    split, jobs = [], []
    for q, members in pool.groupby(pool):
        stocks = rng.permutation(members.index)
        groups = np.split(
            stocks, np.rint(len(stocks) * np.array([0.50, 0.65, 0.80])).astype(int)
        )
        for role, ids in zip(ROLE_YEARS, groups, strict=True):
            split.extend((int(s), int(q), role) for s in ids)
    market = inputs["market"]
    for sid, q, role in sorted(split):
        year0, year1 = ROLE_YEARS[role]
        block = np.flatnonzero(
            (market.index.year >= year0) & (market.index.year <= year1)
        )
        # The lagged market initialization and every future score stay in the same block.
        starts = np.arange(block[0] + 20, block[-1] - SIZE + 2)
        available = by_stock[sid]
        # A real anchor predates even the first simulated return; its pair is never separated.
        starts = starts[market.index[starts - 1] >= available.session.min()]
        for rep in range(3 if role in ("training", "test") else 2):
            start = int(rng.choice(starts))
            known = available[available.session.le(market.index[start - 1])]
            anchor = known.iloc[rng.integers(len(known))]
            jobs.append(
                Draw(
                    role,
                    f"dev8-{role}-{sid}-{rep}",
                    sid,
                    int(rng.integers(2**32)),
                    start,
                    int(rng.integers(PRE, PRE + 51)),
                    float(anchor.beta_after),
                    float(anchor.residual_sd),
                    str(anchor.session.date()),
                    q,
                )
            )
    return pd.DataFrame(split, columns=["stock_id", "size_quintile", "role"]), jobs


def observable_features(
    history, settings, *, robust, include_terminal=False, return_reference=False
):
    """One reference and one feature producer for every real and simulated series."""
    clock = history.calendar
    keep = PairSelection(
        stock_terminal=False,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=False,
    )
    ref = estimate_reference(
        history,
        settings,
        residual_selection=keep,
        update_selection=keep,
        start=clock.sessions[0],
        end=clock.sessions[-1],
    )
    z = features_from_reference(ref, include_robust=robust)
    keys = ["series_id", "session"]
    r = ref.rows
    z = z.merge(
        r[[*keys, "stock_excess", "paired_return_available"]],
        on=keys,
        validate="one_to_one",
    )
    if robust:
        slow = []
        for _, g in r.groupby("series_id", sort=False):
            xx = g.market_excess.where(g.update_applied)
            yy = g.stock_excess.where(g.update_applied)
            s = g[keys].copy()
            for half in SLOW_SPEEDS:
                ew = xx.ewm(
                    halflife=half,
                    min_periods=settings.min_observations,
                    ignore_na=False,
                )
                s[f"ew_slow_{half}"] = ew_slope(ew, yy, settings.shrinkage)[0]
            slow.append(s)
        z = z.merge(pd.concat(slow), on=keys, validate="one_to_one")
    if include_terminal:
        z = z.merge(r[[*keys, "is_terminal"]], on=keys, validate="one_to_one")
    return (z, r[[*keys, "beta_before"]]) if return_reference else z


_WORK = {}


def setup_worker(inputs, destination):
    _WORK.clear()
    _WORK.update(inputs, destination=Path(destination))


def _family_variants(job):
    data = _WORK
    market = data["market"]
    start = job.start
    generator = FixedMarketFamily(
        data["law"],
        market.iloc[start : start + SIZE],
        job.beta,
        job.scale,
        job.onset,
        previous_session=market.index[start - 1],
        preceding_market=tuple(market.iloc[start - 20 : start]),
    )
    request = FamilyRequest(job.family, job.seed, IDS)
    (family,) = run_monte_carlo(generator, [request])
    variants = [("ordinary", family)]
    if job.role == "test":
        for stress in (1.5, 2.0):
            v_req = FamilyRequest(job.family, job.seed, {"V": f"V-stress-{stress:g}"})
            (sibling,) = run_monte_carlo(replace(generator, v_stress=stress), [v_req])
            variants.append((f"Vx{stress:g}", sibling))
    return variants


def declare_draw(job):
    try:
        variants = _family_variants(job)
    except OnsetCollision:
        return None
    return pd.concat(
        [family.path_manifest.assign(variant=variant) for variant, family in variants],
        ignore_index=True,
    )


def materialize_draw(job):
    data = _WORK
    if "sample_plan" not in data:
        data["sample_plan"] = load_sample_plan(data["destination"])
    plan = data["sample_plan"]
    try:
        variants = _family_variants(job)
    except OnsetCollision:
        if job.family in plan.family_splits:
            raise ValueError("An admitted family failed its deterministic replay")
        return {
            "family": job.family,
            "accepted": False,
            "reason": "onset_background_jump",
        }
    frames = []
    for variant, f in variants:
        t = f.truth.loc[
            :, ["series_id", "session", "mechanism", "true_beta"]
        ].sort_values(["series_id", "session"])
        clock = f.history.calendar.sessions
        z, batch = samples_for(
            f,
            lambda history: observable_features(
                history,
                data["settings"],
                robust=job.role == "test",
                return_reference=True,
            ),
            plan,
            clock[job.onset],
            clock[PRE + SIGNALS - 1],
        )
        label = (
            batch.targets[["series_id", "session", "future_beta_2", "future_beta_3"]]
            .rename(
                columns={
                    "future_beta_2": "true_beta_h2",
                    "future_beta_3": "true_beta_h3",
                }
            )
            .assign(supervised=True)
        )
        t = t.merge(
            label, on=["series_id", "session"], how="left", validate="one_to_one"
        )
        t["supervised"] = t["supervised"].eq(True)
        if variant == "ordinary":
            sample_file = Path("samples") / job.role / (job.family + ".pkl")
            target = data["destination"] / sample_file
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as handle:
                pickle.dump(batch, handle, protocol=pickle.HIGHEST_PROTOCOL)
            sample_sha = sha(target)
        z = z.merge(t, on=["series_id", "session"], validate="one_to_one")
        rel = z.groupby("series_id").cumcount()
        for horizon in (2, 3):
            for field in ("stock_excess", "market_excess"):
                z[f"{field}_h{horizon}"] = z.groupby("series_id")[field].shift(-horizon)
        z = z.assign(
            relative_day=rel - job.onset,
            stock_id=job.stock,
            family_id=job.family,
            innovation_group_id=f.innovation_group_id,
            variant=variant,
            observed_market_id=f.history.market_id,
            size_quintile=job.quintile,
            base_weight=1.0,
            stock_can_trade=True,
            market_can_trade=True,
            is_terminal=False,
        )
        # Include a prior-close diagnostic and future outcomes in addition to the fixed decision grid.
        frames.append(z.loc[rel.ge(PRE - 1)].copy())
    path = data["destination"] / job.role / f"{job.family}.parquet"
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False)
    return {
        "family": job.family,
        "accepted": True,
        "reason": "",
        "sha256": sha(path),
        "sample_file": sample_file.as_posix(),
        "sample_sha256": sample_sha,
    }


def materialize_real(members):
    data = _WORK
    prepared = stock_batch(data, members)
    z = observable_features(
        prepared.history, data["settings"], robust=True, include_terminal=True
    )
    keys = ["series_id", "session"]
    z = z.merge(
        prepared.market_facts[[*keys, "stock_can_trade", "market_can_trade"]],
        on=keys,
        validate="one_to_one",
    )
    z["size_quintile"] = z.series_id.map(
        data["cohort"].set_index("permno").size_quintile
    )
    z["observed_market_id"] = prepared.history.market_id
    z = z.sort_values(["series_id", "session"], ignore_index=True)
    name = f"real-input-{members[0]}.parquet"
    path = data["destination"] / "real" / name
    z.to_parquet(path, index=False)
    return {
        "file": name,
        "rows": len(z),
        "stocks": z.series_id.nunique(),
        "sha256": sha(path),
    }


def planned_draws(pool, inputs, destination, jobs):
    declarations = pool.map(declare_draw, jobs, chunksize=4)
    freeze_plan(
        destination, declarations, jobs, inputs["market"].index, PRE + SIGNALS, SIZE
    )
    return pd.DataFrame(pool.map(materialize_draw, jobs, chunksize=4))


def load_real_clock(inputs):
    """Restore the Step 8 observation calendar, including its preceding close."""
    inputs = Path(inputs)
    receipt = json.loads((inputs / "source-calendar.json").read_text())
    sessions = pd.read_parquet(
        verified(inputs / "sample-market.parquet", receipt["sessions_sha256"])
    ).session
    clock = TradingCalendar(sessions, previous_session=receipt["previous_session"])
    if clock.clock_id != receipt["clock_id"]:
        raise ValueError("Real observation calendar differs from its receipt")
    return clock


def prepare(study, calibration, destination, workers=4, *, rf_unit=None):
    destination = Path(destination)
    inputs = load_inputs(study, calibration, rf_unit=rf_unit)
    for group in (*ROLE_YEARS, "real"):
        (destination / group).mkdir(parents=True, exist_ok=True)
    split, jobs = roster(inputs)
    split.to_csv(destination / "stock-splits.csv", index=False)
    pd.DataFrame(jobs).to_csv(destination / "requested-families.csv", index=False)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=setup_worker,
        initargs=(inputs, destination),
    ) as pool:
        outcomes = planned_draws(pool, inputs, destination, jobs)
        outcomes.to_csv(destination / "family-admissions.csv", index=False)
        real = list(pool.map(materialize_real, inputs["real"]))
    pd.DataFrame(real).to_csv(destination / "real-inputs.csv", index=False)
    clock = TradingCalendar(
        inputs["market"].index, previous_session=inputs["previous_session"]
    )
    (destination / "source-calendar.json").write_text(
        json.dumps(
            dict(
                clock_id=clock.clock_id,
                previous_session=str(clock.previous_session.date()),
                sessions_sha256=sha(destination / "sample-market.parquet"),
            ),
            sort_keys=True,
        )
        + "\n"
    )
    return destination


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--rf-unit", choices=["decimal", "percent"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(
        args.study,
        args.calibration,
        args.destination,
        args.workers,
        rf_unit=args.rf_unit,
    )
