"""Rebuild the private Step 7 law from the project's authorized training extract."""

import argparse
from dataclasses import asdict, replace
from datetime import date
from functools import partial
import hashlib
import json
from pathlib import Path
from shutil import which
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from hedging.domain import MECHANISMS, PairSelection, TradingCalendar
from hedging.paths import data_root, project_root
from hedging.real_data import prepare_ciz_observations
from hedging.real_data.ciz import ciz_return_status
from hedging.real_data.cohort_io import SPY_PERMNO, load_fixed_cohort
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference
from hedging.reference.methods.ew_math import ew_slope
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.fixed_market import (
    FixedDesignBackground,
    FixedMarketFamily,
    OnsetCollision,
    load_frozen_law,
    market_state,
)
from hedging.simulation.methods.fixed_market.fit_background import fit_background
from hedging.simulation.methods.fixed_market.fit_shocks import fit_stock_shocks
from hedging.simulation.methods.gaussian.calibration import (
    CalibrationPeriod,
    CalibrationSettings,
    calibrate_simulator,
)

FIRST, LAST = date(2006, 1, 3), date(2009, 12, 31)
FIELDS = """permno dlycaldt dlyprevdt dlyret dlyvol dlyprcflg conditionaltype
tradingstatusflg dlydelflg dlyretmissflg dlyretdurflg""".split()
FILES = {
    "final_fit": "intervention-fit.json",
    "background_fit": "background-fit.json",
    "v2_fit": "prior-intervention-fit.json",
    "o_marks": "training-o.parquet",
    "episode_marks": "training-episodes.parquet",
    "v_marks": "training-V-marks.parquet",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def training_partitions(study, subpath, columns, keys, date_key, receipts):
    """Read only training rows, fingerprinting each contributing dataset fragment."""
    dataset = ds.dataset(study / subpath, format="parquet")
    day = ds.field(date_key)
    bounds = (day >= FIRST) & (day <= LAST)
    pieces = []
    for fragment in dataset.get_fragments(filter=bounds):
        table = fragment.to_table(columns=columns, filter=bounds)
        if not table.num_rows:
            continue
        path = Path(fragment.path)
        ordered = table.sort_by([(key, "ascending") for key in keys])
        ordered = ordered.combine_chunks().replace_schema_metadata(None)
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, ordered.schema) as writer:
            writer.write_table(ordered)
        record = {"training_rows_sha256": hashlib.sha256(sink.getvalue()).hexdigest()}
        if fragment.metadata.num_rows == table.num_rows:
            record["file_sha256"] = digest(path)
        receipts[path.relative_to(study).as_posix()] = record
        pieces.append(table.to_pandas())
    if not pieces:
        raise ValueError(f"No 2006–2009 training rows in {subpath}")
    return pd.concat(pieces, ignore_index=True)


def load_training_study(study, *, rf_unit=None):
    """Load a stock-batch or annual CIZ extract on the same bounded training clock."""
    study = Path(study).resolve()
    meta = json.loads((study / "manifest.json").read_text())
    if meta.get("spy_permno") != SPY_PERMNO:
        raise ValueError("The study manifest must identify SPY")
    try:
        start, end = map(date.fromisoformat, meta["date_bounds"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Expected the study extraction date_bounds in its manifest"
        ) from exc
    inclusive = meta.get("inclusive_end")
    if (
        not isinstance(inclusive, bool)
        or start > FIRST
        or end < LAST
        or (end == LAST and not inclusive)
    ):
        raise ValueError(
            "The declared study dates must cover the full training interval"
        )
    declared = meta.get("rf_unit")
    if rf_unit is not None and declared is not None and declared != rf_unit:
        raise ValueError("Explicit RF unit conflicts with the study manifest")
    unit = declared if rf_unit is None else rf_unit
    if unit not in ("decimal", "percent"):
        raise ValueError(
            "Supply the verified RF unit with --rf-unit decimal or --rf-unit percent"
        )
    cohort_file = study / "cohort.parquet"
    members = load_fixed_cohort(cohort_file).permno.to_numpy()
    receipts = {}
    hashes = {
        "cohort.parquet": digest(cohort_file),
        "manifest.json": digest(study / "manifest.json"),
        "rf_unit": unit,
        "training_partitions": receipts,
    }
    daily = training_partitions(
        study, "daily", FIELDS, ["permno", "dlycaldt"], "dlycaldt", receipts
    )
    spy = daily.loc[daily.permno.eq(SPY_PERMNO)].sort_values("dlycaldt")
    sessions = pd.DatetimeIndex(spy.dlycaldt)
    if (
        sessions.empty
        or sessions[0].date() != FIRST
        or sessions[-1].date() != LAST
        or not sessions.is_unique
        or not np.array_equal(
            spy.dlyprevdt.to_numpy()[1:], spy.dlycaldt.to_numpy()[:-1]
        )
    ):
        raise ValueError("Incomplete or inconsistent training SPY session chain")
    previous = pd.Series(sessions, index=sessions).shift()
    previous.iloc[0] = pd.Timestamp(spy.dlyprevdt.iloc[0])
    if (
        not ciz_return_status(spy, previous).eq("observed").all()
        or not spy.dlydelflg.eq("N").all()
    ):
        raise ValueError(
            "The fixed market requires observed one-session, nonterminal SPY returns"
        )
    rf = training_partitions(
        study, "factors.parquet", ["date", "rf"], ["date"], "date", receipts
    )
    rf = rf.sort_values("date")
    rf["rf"] = pd.to_numeric(rf.rf, errors="raise").astype(float)
    if unit == "percent":
        rf["rf"] = rf.rf / 100
    if not sessions.equals(pd.DatetimeIndex(rf.date)) or not np.isfinite(rf.rf).all():
        raise ValueError("RF must cover every training SPY session exactly once")
    market = pd.Series(
        pd.to_numeric(spy.dlyret).to_numpy(dtype=float) - rf.rf.to_numpy(),
        index=sessions,
    )
    clock = TradingCalendar(sessions, previous_session=spy.dlyprevdt.iloc[0])
    return members, daily, rf, market, clock, hashes


def training_reference(members, daily, rf, market, clock, source_id):
    """Estimate pooled EW shrinkage and recover the original month-end anchors."""
    settings = ReferenceSettings(half_life=126, min_observations=126, shrinkage=0.0)
    selection = PairSelection(
        stock_terminal=False,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=False,
    )
    start, end = market.index[[0, -1]]
    period = CalibrationPeriod(
        initialization_start=start,
        residual_history_start=start,
        development_start=start,
        development_end=end,
    )
    scales = CalibrationSettings(
        window_sessions=252, min_residuals=200, require_month_end_pair=True
    )

    def histories():
        for block in np.array_split(members, 10):
            rows = daily.loc[daily.permno.isin([*block, SPY_PERMNO])]
            yield prepare_ciz_observations(
                rows, rf, block, market_id=SPY_PERMNO, calendar=clock, rf_unit="decimal"
            ).history

    def estimate(history, fit):
        return estimate_reference(
            history,
            fit,
            start=start,
            end=end,
            residual_selection=selection,
            update_selection=selection,
        )

    cross = square = 0.0
    for history in histories():
        left = estimate(history, settings).rows.residual.to_numpy()
        right = estimate(
            history, replace(settings, shrinkage=1.0)
        ).rows.residual.to_numpy()
        delta = right - left
        cross += np.nansum(left * delta)
        square += np.nansum(delta * delta)
    if not square > 0:
        raise ValueError("Pooled training residuals do not identify shrinkage")
    settings = replace(settings, shrinkage=float(np.clip(-cross / square, 0, 1)))
    panels, anchors = [], []
    for history in histories():
        result = estimate(history, settings)
        rows = result.rows
        y = rows.stock_excess.where(rows.residual_selected)
        panels.append(rows[["session", "series_id", "residual"]].assign(y=y))
        anchors.append(
            calibrate_simulator(
                result,
                period=period,
                settings=scales,
                selection=selection,
                expected_market_id=SPY_PERMNO,
                source_id=source_id,
                artifact_id="fixed-market/training-anchors",
            ).records
        )
    panel = pd.concat(panels, ignore_index=True)
    matrices = {
        field: panel.pivot(index="session", columns="series_id", values=field)
        .reindex(index=market.index, columns=members)
        .to_numpy()
        for field in ("y", "residual")
    }
    all_anchors = pd.concat(anchors, ignore_index=True)
    eligible = all_anchors.loc[
        all_anchors.sd_usable
        & all_anchors.residual_sd.gt(0)
        & np.isfinite(all_anchors.beta_after)
    ]
    return settings, matrices, eligible


def reference_residuals(x, y, settings):
    """Score independent null stocks using their own lagged EW intercept and slope."""
    values = np.asarray(y, dtype=float)
    stock = pd.DataFrame(values)
    paired = pd.DataFrame(np.broadcast_to(np.asarray(x)[:, None], stock.shape)).where(
        stock.notna()
    )
    options = dict(
        halflife=settings.half_life,
        min_periods=settings.min_observations,
        adjust=True,
        ignore_na=False,
    )
    market_ew = paired.ewm(**options)
    beta, _, _ = ew_slope(market_ew, stock, settings.shrinkage)
    intercept = stock.ewm(**options).mean() - beta * market_ew.mean()
    residual = (stock - intercept.shift() - beta.shift() * paired).to_numpy()
    return residual[:, 0] if values.ndim == 1 else residual


def write_law(directory, background_record, shocks):
    """Write the six inputs and return arguments accepted by load_frozen_law."""
    files = {key: directory / name for key, name in FILES.items()}
    write_json(files["background_fit"], background_record)
    for key, table in (
        ("o_marks", shocks.o_marks),
        ("episode_marks", shocks.episode_marks),
        ("v_marks", shocks.v_marks),
    ):
        table.to_parquet(files[key], index=False)
    bg_hash = digest(files["background_fit"])
    write_json(
        files["v2_fit"],
        {"O": shocks.o_fit, "episodes": shocks.v2_episodes, "background": bg_hash},
    )
    write_json(
        files["final_fit"],
        {
            "dgp_id": "fixed-design-excess-stock-shocks",
            "dgp_version": "final-netB-robust-v1",
            "O": shocks.o_fit,
            "episodes": shocks.final_episodes,
            "median_abs_B": shocks.median_abs_b,
            "background": bg_hash,
            "v2": digest(files["v2_fit"]),
            "V_marks": digest(files["v_marks"]),
            "source_marks": {
                files[k].name: digest(files[k]) for k in ("o_marks", "episode_marks")
            },
        },
    )
    return {**files, "expected_sha256": digest(files["final_fit"])}


def first_family(law, market, anchors):
    """Use a dated training anchor, then an independent seed on its subsequent SPY window."""
    anchor = anchors.sort_values(["session", "series_id"]).iloc[0]
    pos = market.index.get_loc(anchor.session) + 1
    window = market.iloc[pos : pos + 274]
    if len(window) < 274:
        raise ValueError(
            "Training history cannot supply the scheduled smoke-test window"
        )
    generate = FixedMarketFamily(
        law,
        window,
        float(anchor.beta_after),
        float(anchor.residual_sd),
        252,
        previous_session=anchor.session,
        preceding_market=tuple(market.iloc[:pos].tail(20)),
    )
    tokens = {kind: i for i, kind in enumerate(MECHANISMS)}
    for seed in range(64):
        request = FamilyRequest("calibration-smoke", seed, tokens)
        try:
            (family,) = run_monte_carlo(generate, [request])
            return {
                "seed": seed,
                "generation_id": family.generation_id,
                "family_id": request.family_id,
                "path_ids": tokens,
                "anchor_session": str(anchor.session.date()),
                "anchor_series_id": int(anchor.series_id),
                "window_start": str(window.index[0].date()),
                "window_end": str(window.index[-1].date()),
                "onset": generate.onset,
            }
        except OnsetCollision:
            continue
    raise RuntimeError("All smoke-test onsets collided with a background jump")


def rebuild(study, output, *, rf_unit=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new private output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    members, daily, rf, market, clock, hashes = load_training_study(
        study, rf_unit=rf_unit
    )
    source_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    print("Estimating the training reference and month-end anchors", flush=True)
    settings, matrices, anchors = training_reference(
        members, daily, rf, market, clock, source_id
    )
    x = market.to_numpy()
    print("Fitting the two-pass stock background", flush=True)
    bg = fit_background(market.index, x, matrices["residual"])
    spill, z, var = market_state(x, bg.market_sd)
    background = FixedDesignBackground(x, spill, z, var, bg.score_vol, bg.jump_law)
    params = anchors.groupby("series_id")[["beta_after", "residual_sd"]].median()
    mask = np.isin(members, params.index)
    selected = params.loc[members[mask]]
    print("Calibrating empirical shocks and constant-beta nulls", flush=True)
    shocks = fit_stock_shocks(
        sessions=market.index,
        stock_ids=members[mask],
        stock_excess=matrices["y"][:, mask],
        residuals=matrices["residual"][:, mask],
        anchor_beta=selected.beta_after.to_numpy(),
        residual_scale=selected.residual_sd.to_numpy(),
        background=background,
        reference_residuals=partial(reference_residuals, settings=settings),
        risk_free_return=0.0,
        batch_reference=True,
    )
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".calibrating-") as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        files = write_law(bundle, bg.as_record(), shocks)
        law = load_frozen_law(**files)
        smoke = first_family(law, market, anchors)
        anchors[["series_id", "session", "beta_after", "residual_sd"]].to_parquet(
            bundle / "training-anchors.parquet", index=False
        )
        market.rename("market_excess").rename_axis("session").reset_index().to_parquet(
            bundle / "training-market.parquet", index=False
        )
        design_files = {
            name: digest(bundle / name)
            for name in ("training-anchors.parquet", "training-market.parquet")
        }
        root = project_root(Path(__file__))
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
        write_json(
            bundle / "manifest.json",
            {
                "code_revision": revision,
                "design_files": design_files,
                "producer_sha256": digest(Path(__file__)),
                "lockfile_sha256": digest(root / "uv.lock"),
                "training_start": str(FIRST),
                "training_end": str(LAST),
                "source": hashes,
                "reference": asdict(settings),
                "files": FILES,
                "law": law.fit_id,
                "smoke_family": smoke,
            },
        )
        bundle.rename(output)
    print(
        f"Verified paired N/O/V/B family. Private manifest: {output / 'manifest.json'}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", type=Path, default=data_root() / "cohort_2005_ciz" / "study"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root() / "reports" / "fixed-market-calibration",
    )
    parser.add_argument(
        "--rf-unit",
        choices=("decimal", "percent"),
        help="Verified units in factors.parquet; required when the study manifest omits them.",
    )
    args = parser.parse_args()
    rebuild(args.study, args.output, rf_unit=args.rf_unit)
