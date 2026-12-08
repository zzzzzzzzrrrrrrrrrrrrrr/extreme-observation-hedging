"""Read development-only CIZ inputs, binding the training slice to the Step 7 fit."""

from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from hedging.domain import TradingCalendar
from hedging.real_data import prepare_ciz_observations
from hedging.real_data.cohort_io import SPY_PERMNO, load_fixed_cohort

__all__ = ["FIRST", "TRAIN_END", "size_quintiles", "stock_batch", "study_design"]


FIRST = date(2006, 1, 3)
TRAIN_END = date(2009, 12, 31)
LAST = date(2014, 12, 31)
FIELDS = """permno dlycaldt dlyprevdt dlyret dlyvol dlyprcflg conditionaltype
tradingstatusflg dlydelflg dlyretmissflg dlyretdurflg""".split()


def size_quintiles(cohort):
    """Normalize the two published names for the saved formation stratum."""
    aliases = [col for col in ("size_quintile", "size_stratum") if col in cohort]
    if not aliases:
        raise ValueError("The fixed cohort needs size_quintile or size_stratum")
    values = cohort[aliases].apply(pd.to_numeric, errors="raise")
    if not values.isin(range(1, 6)).all().all() or (values.nunique(axis=1) != 1).any():
        raise ValueError("Formation size strata must agree and contain integers 1–5")
    return values.iloc[:, 0].astype(int)


def _hash_table(table, keys):
    ordered = table.sort_by([(key, "ascending") for key in keys])
    ordered = ordered.combine_chunks().replace_schema_metadata(None)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, ordered.schema) as writer:
        writer.write_table(ordered)
    return hashlib.sha256(sink.getvalue()).hexdigest()


def _market_sources(
    study, name, day, columns, keys, train_hashes, dev_hashes, *, members=()
):
    """Hash bounded fragments and keep only the shared market leg for simulation."""
    dates = ds.field(day)
    dev = (dates >= FIRST) & (dates <= LAST)
    train = (dates >= FIRST) & (dates <= TRAIN_END)
    pieces = []
    for fragment in ds.dataset(study / name, format="parquet").get_fragments(
        filter=dev
    ):
        rows = fragment.to_table(columns=columns, filter=dev)
        if not rows.num_rows:
            continue
        key = Path(fragment.path).relative_to(study).as_posix()
        dev_hashes[key] = _hash_table(rows, keys)
        training = fragment.to_table(columns=columns, filter=train)
        if training.num_rows:
            train_hashes[key] = _hash_table(training, keys)
        if name == "daily":
            rows = rows.filter(ds.field("permno").isin([SPY_PERMNO, *members]))
        if rows.num_rows:
            pieces.append(rows.to_pandas())
    if not pieces:
        raise ValueError(f"Missing development market observations in {name}")
    return pd.concat(pieces, ignore_index=True).sort_values(day).reset_index(drop=True)


def study_design(study, calibration_source, *, rf_unit):
    study = Path(study).resolve()
    meta = json.loads((study / "manifest.json").read_text())
    start, end = map(date.fromisoformat, meta["date_bounds"])
    inclusive = meta.get("inclusive_end")
    if (
        meta.get("spy_permno") != SPY_PERMNO
        or not isinstance(inclusive, bool)
        or start > FIRST
        or end < LAST
        or (end == LAST and not inclusive)
    ):
        raise ValueError(
            "The declared SPY study must cover the full 2006–2014 development interval"
        )
    declared = meta.get("rf_unit")
    if rf_unit is not None and declared is not None and rf_unit != declared:
        raise ValueError("Explicit RF unit conflicts with the study manifest")
    unit = declared if rf_unit is None else rf_unit
    if unit not in ("decimal", "percent") or calibration_source.get("rf_unit") != unit:
        raise ValueError(
            "Supply the same verified decimal or percent RF unit used to fit Step 7"
        )
    cohort_path = study / "cohort.parquet"
    with cohort_path.open("rb") as f:
        cohort_sha = hashlib.file_digest(f, "sha256").hexdigest()
    if cohort_sha != calibration_source["cohort.parquet"]:
        raise ValueError(
            "Step 8 cohort is different from Step 7's saved formation cohort"
        )
    cohort = load_fixed_cohort(cohort_path)
    cohort["size_quintile"] = size_quintiles(cohort)
    train_hashes, dev_hashes = {}, {}
    history_stock = int(cohort.permno.iloc[0])
    market_rows = _market_sources(
        study,
        "daily",
        "dlycaldt",
        FIELDS,
        ["permno", "dlycaldt"],
        train_hashes,
        dev_hashes,
        members=[history_stock],
    )
    spy = market_rows.loc[market_rows.permno.eq(SPY_PERMNO)]
    rf = _market_sources(
        study,
        "factors.parquet",
        "date",
        ["date", "rf"],
        ["date"],
        train_hashes,
        dev_hashes,
    )
    expected = {
        k: v["training_rows_sha256"]
        for k, v in calibration_source["training_partitions"].items()
    }
    if train_hashes != expected:
        raise ValueError(
            "Training rows or partitions differ from Step 7; calibrate on this same study"
        )
    sessions = pd.DatetimeIndex(spy.dlycaldt, name="session")
    if (
        sessions.empty
        or not sessions.is_unique
        or sessions[0].date() != FIRST
        or sessions[-1].date() != LAST
        or not sessions.equals(pd.DatetimeIndex(rf.date))
        or not np.array_equal(
            spy.dlyprevdt.to_numpy()[1:], spy.dlycaldt.to_numpy()[:-1]
        )
    ):
        raise ValueError(
            "Incomplete or inconsistent development SPY and RF session chain"
        )
    previous = pd.Timestamp(spy.dlyprevdt.iloc[0])
    clock = TradingCalendar(sessions, previous_session=previous)
    # Reuse the CIZ owner to interpret statuses and subtract dated RF. One actual
    # cohort member accompanies SPY for the same observation contract as every stock batch.
    prepared = prepare_ciz_observations(
        market_rows,
        rf,
        [history_stock],
        market_id=SPY_PERMNO,
        calendar=clock,
        rf_unit=unit,
    )
    leg = prepared.history.market_at_close(clock.sessions[-1])
    if (
        not leg.market_status.eq("observed").all()
        or not leg.market_is_terminal.eq(False).fillna(False).all()
        or not np.isfinite(leg.market_excess).all()
    ):
        raise ValueError(
            "SPY needs observed, nonterminal excess returns on every development session"
        )
    market = pd.Series(
        leg.market_excess.to_numpy(dtype=float), index=sessions, name="x"
    )
    dev_hashes["cohort.parquet"] = cohort_sha
    return dict(
        study=study,
        cohort=cohort,
        market=market,
        rf=rf,
        previous_session=previous,
        rf_unit=unit,
        source_real_hashes=dev_hashes,
        market_sha256=hashlib.sha256(
            market.to_csv(float_format="%.17g", lineterminator="\n").encode()
        ).hexdigest(),
    )


def stock_batch(inputs, members):
    """Rebuild the common observation history and trading eligibility for these stocks."""
    rows = pd.read_parquet(
        inputs["study"] / "daily",
        columns=FIELDS,
        filters=[
            ("dlycaldt", ">=", FIRST),
            ("dlycaldt", "<=", LAST),
            ("permno", "in", [*members, SPY_PERMNO]),
        ],
    )
    clock = TradingCalendar(
        inputs["market"].index, previous_session=inputs["previous_session"]
    )
    return prepare_ciz_observations(
        rows,
        inputs["rf"],
        members,
        market_id=SPY_PERMNO,
        calendar=clock,
        rf_unit=inputs["rf_unit"],
    )
