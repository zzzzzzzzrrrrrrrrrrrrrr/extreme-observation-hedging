"""Freeze the paired-path sampling plan and read its private supervised deliveries."""

import hashlib
import json
from pathlib import Path
import pickle

import pandas as pd

from hedging.domain import TradingCalendar
from hedging.features.methods.step8 import (
    BASE_FEATURES,
    BO_FEATURES,
    BV_FEATURES,
    FEATURE_SPEC_ID,
)
from hedging.samples import SamplePlan, build_samples, verify_sample_delivery

ROLES = dict(
    training="training",
    tuning="tuning",
    calibration="probability_calibration",
    test="final_evaluation",
)
FEATURES = tuple(dict.fromkeys((*BASE_FEATURES, *BO_FEATURES, *BV_FEATURES)))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path, expected):
    path = Path(path)
    if sha(path) != expected:
        raise ValueError(f"Frozen input hash mismatch: {path.name}")
    return path


def _make_plan(paths, market):
    clocks = {}
    for row in paths.drop_duplicates("clock_id").itertuples():
        lo, hi = market.get_loc(row.first_session), market.get_loc(row.last_session)
        if lo == 0:
            raise ValueError("A scheduled window needs its preceding market session")
        clock = TradingCalendar(market[lo : hi + 1], previous_session=market[lo - 1])
        clocks[clock.clock_id] = clock
    assignments = (
        paths[["family_id", "role"]]
        .drop_duplicates()
        .set_index("family_id", verify_integrity=True)
    )
    return SamplePlan(
        paths,
        calendars=clocks.values(),
        family_splits=assignments.role.map(ROLES).to_dict(),
    )


def freeze_plan(root, declarations, jobs, market, signal_count, size):
    """Reconcile simulator announcements with the independently scheduled roles, dates and siblings."""
    root = Path(root)
    manifests = []
    for job, declared in zip(jobs, declarations, strict=True):
        if declared is None:
            continue
        expected = {("ordinary", k) for k in "NOVB"}
        if job.role == "test":
            expected.update({("Vx1.5", "V"), ("Vx2", "V")})
        if (
            len(declared) != len(expected)
            or set(zip(declared.variant, declared.mechanism, strict=True)) != expected
            or not declared.family_id.eq(job.family).all()
            or not declared.first_session.eq(market[job.start]).all()
            or not declared.first_signal_session.eq(market[job.start + job.onset]).all()
            or not declared.last_session.eq(market[job.start + size - 1]).all()
            or declared.innovation_group_id.nunique() != 1
        ):
            raise ValueError(
                f"Producer declaration differs from the scheduled family: {job.family}"
            )
        manifests.append(
            declared.assign(
                role=job.role, last_signal=market[job.start + signal_count - 1]
            )
        )
    if not manifests:
        raise ValueError("No admitted families for the declared sample plan")
    paths = pd.concat(manifests, ignore_index=True)
    plan = _make_plan(paths, market)
    p = root / "sample-paths.parquet"
    clock = root / "sample-market.parquet"
    paths.to_parquet(p, index=False)
    pd.DataFrame({"session": market}).to_parquet(clock, index=False)
    record = dict(
        plan_id=plan.plan_id, files={file.name: sha(file) for file in (p, clock)}
    )
    (root / "sample-plan.json").write_text(json.dumps(record, sort_keys=True) + "\n")
    return plan


def _plan_parts(root):
    root = Path(root)
    meta = json.loads((root / "sample-plan.json").read_text())
    files = meta["files"]
    paths = pd.read_parquet(
        verified(root / "sample-paths.parquet", files["sample-paths.parquet"])
    )
    market = pd.DatetimeIndex(
        pd.read_parquet(
            verified(root / "sample-market.parquet", files["sample-market.parquet"])
        ).session
    )
    plan = _make_plan(paths, market)
    if plan.plan_id != meta["plan_id"]:
        raise ValueError("Reconstructed sample plan differs from its producer receipt")
    return plan, paths


def load_sample_plan(root):
    return _plan_parts(root)[0]


def load_sample_population_inputs(root, role):
    """Restore the verified ordinary SupervisedSamples plus each path's declared window."""
    root = Path(root)
    plan, paths = _plan_parts(root)
    wanted = paths.loc[paths.role.eq(role) & paths.variant.eq("ordinary")]
    admissions = pd.read_csv(root / "family-admissions.csv").set_index(
        "family", verify_integrity=True
    )
    expected = set(wanted.family_id)
    admitted = set(admissions.loc[admissions.accepted].index)
    if not expected or set(paths.family_id) != admitted:
        raise ValueError(f"Incomplete ordinary sample delivery for {role}")
    batches = []
    for family in sorted(expected):
        row = admissions.loc[family]
        with verified(root / row.sample_file, row.sample_sha256).open("rb") as stream:
            batches.append(pickle.load(stream))
    windows = {
        r.series_id: (r.first_signal_session, r.last_signal, r.last_session)
        for r in wanted.itertuples()
    }
    verify_sample_delivery(
        batches,
        plan=plan,
        windows=windows,
        feature_spec_id=FEATURE_SPEC_ID,
        feature_columns=FEATURES,
        path_ids=list(windows),
    )
    return plan, tuple(batches), windows


def samples_for(family, produce, plan, first, last):
    """Compute from the supplied history inside the simulator's observable boundary."""
    keys = ["series_id", "session"]

    def signals(history):
        nonlocal tape, reference_rows
        tape, reference_rows = produce(history)
        return tape[[*keys, *FEATURES]]

    tape = reference_rows = None
    signal = family.feature_artifact(signals, feature_spec_id=FEATURE_SPEC_ID)
    # beta_before is independently keyed from the reference fit used by the feature producer.
    reference = family.feature_artifact(
        lambda _: reference_rows, feature_spec_id=FEATURE_SPEC_ID
    )
    batch = build_samples(
        signal,
        family.truth,
        family.history.calendar,
        reference=reference,
        plan=plan,
        path_ids=family.path_manifest.series_id.tolist(),
        feature_columns=FEATURES,
        first_signal=first,
        last_signal=last,
        last_target=family.history.calendar.sessions[-1],
    )
    return tape, batch
