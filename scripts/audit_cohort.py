"""Reconcile the archived fixed-cohort acquisition without requesting or selecting securities."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hedging.paths import data_root, project_root
from hedging.real_data.ciz import ciz_return_status
from hedging.real_data.cohort_io import SPY_PERMNO, load_fixed_cohort
from hedging.real_data.universe import audit_fixed_membership, formation_eligible_pool


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(folder):
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))


def formation_evidence(root):
    formation = root / "formation"
    meta = manifest(formation)
    snapshot = pd.read_parquet(formation / "snapshot.parquet")
    history = pd.read_parquet(formation / "history")
    clock = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(formation / "calendar.parquet")["dlycaldt"])
    )
    for name, table in (
        ("snapshot", snapshot),
        ("history", history),
        ("calendar", clock),
    ):
        require(len(table) == meta["rows"][name], f"Formation count mismatch: {name}")
    require(meta["spy_permno"] == SPY_PERMNO, "Unexpected formation market identity.")
    require(
        snapshot.permno.is_unique and clock.is_unique,
        "Duplicate snapshot or calendar identity.",
    )
    require(
        not history.duplicated(["permno", "dlycaldt"]).any(),
        "Duplicate formation security/date.",
    )
    require(
        set(snapshot.permno) == set(history.permno),
        "Candidate history membership differs from snapshot.",
    )
    require(
        pd.to_datetime(history.dlycaldt).isin(clock).all(),
        "Formation history outside its calendar.",
    )

    saved = load_fixed_cohort(root / "cohort.parquet")
    pd.testing.assert_frame_equal(
        saved, load_fixed_cohort(root / "study" / "cohort.parquet"), check_exact=True
    )
    original = pd.read_csv(
        root / "selected_stocks_2005.csv",
        keep_default_na=False,
        float_precision="round_trip",
    )
    pool = formation_eligible_pool(
        snapshot,
        history,
        clock,
        formation_date="2005-12-30",
        lookback_sessions=252,
        min_return_days=200,
        min_trading_days=200,
    )
    ranked = audit_fixed_membership(saved, pool, recorded_membership=original)
    formed = ranked.loc[ranked.in_saved_cohort].set_index("permno").sort_index()
    original = original.set_index("permno").sort_index()
    columns = {
        "dlycaldt": "formation_date",
        "permco": "permco",
        "ticker": "formation_ticker",
        "primaryexch": "formation_exchange_code",
        "siccd": "formation_sic",
        "dlycap": "formation_market_cap_usd_thousands",
        "size_stratum": "size_quintile",
        "return_days": "preformation_return_days",
        "trading_days": "preformation_positive_volume_days",
    }
    # Compare all reported identity and formation values by PERMNO, independently of file order.
    for source in (formed, saved.set_index("permno").sort_index()):
        copy = source[list(columns)].rename(columns=columns)
        copy["formation_date"] = pd.to_datetime(copy.formation_date).dt.strftime(
            "%Y-%m-%d"
        )
        pd.testing.assert_frame_equal(
            copy[original.columns], original, check_dtype=False, check_exact=True
        )
    identity = original[["permco", "formation_ticker", "size_quintile"]].copy()
    identity["formation_permno"] = formed.index
    identity["formation_rank"] = formed["size_rank"]
    strata = ranked.groupby("size_stratum").in_saved_cohort.agg(["size", "sum"])
    evidence = {
        "formation_extract": meta,
        "documented_selection_seed": 2005,
        "eligible_securities": len(ranked),
        "unique_formation_issuers": int(identity.permco.nunique()),
        "strata_eligible_and_selected": strata.to_dict(orient="index"),
        "list_columns": ["permno", *original.columns],
        "selection_check": "Formation ranks, eligibility, quotas and membership copies reconciled. No new draw.",
    }
    return identity, clock, evidence


def study_records(root, members, formation_clock):
    study = root / "study"
    meta = manifest(study)
    require(
        meta["spy_permno"] == SPY_PERMNO and meta["rows"]["cohort"] == len(members),
        "Study manifest has a different market or cohort size.",
    )
    ids = sorted([*members, SPY_PERMNO])
    # The saved extraction partitions sorted PERMNOs at offsets 0, 30, ..., 480.
    # The manifest retains parameterized SQL; shard reconciliation checks returned identities.
    shards = sorted((study / "daily").glob("*.parquet"))
    require(
        [p.stem for p in shards] == [f"{i:05d}" for i in range(0, len(ids), 30)],
        "Missing or unexpected daily shard.",
    )
    batches = []
    for path in shards:
        batch = pd.read_parquet(path)
        start = int(path.stem)
        require(
            set(batch.permno) == set(ids[start : start + 30]),
            f"Unexpected PERMNOs in {path.name}.",
        )
        batches.append(batch)
    daily = pd.concat(batches, ignore_index=True)
    daily["dlycaldt"] = pd.to_datetime(daily.dlycaldt)
    require(
        not daily.duplicated(["permno", "dlycaldt"]).any(),
        "Duplicate study security/date.",
    )
    factors = pd.read_parquet(study / "factors.parquet")
    sessions = pd.DatetimeIndex(pd.to_datetime(factors.date)).sort_values()
    spy_sessions = pd.DatetimeIndex(
        daily.loc[daily.permno.eq(SPY_PERMNO), "dlycaldt"]
    ).sort_values()
    require(
        sessions.is_unique and sessions.equals(spy_sessions),
        "SPY/FF session clocks disagree.",
    )
    require(daily.dlycaldt.isin(sessions).all(), "Stock rows outside the study clock.")
    require(
        (len(daily), len(factors)) == (meta["rows"]["daily"], meta["rows"]["factors"]),
        "Study row counts disagree with saved manifest.",
    )
    require(
        meta["date_bounds"] == ["2005-01-01", "2026-01-01"]
        and not meta["inclusive_end"]
        and sessions.min() >= pd.Timestamp(meta["date_bounds"][0])
        and sessions.max() < pd.Timestamp(meta["date_bounds"][1]),
        "Unexpected study bounds.",
    )
    # Use only earlier formation sessions as a source for the first study predecessor.
    clock = formation_clock[formation_clock < sessions[0]].union(sessions).sort_values()
    previous = pd.Series(clock, index=clock).shift()
    stocks = daily.loc[daily.permno.ne(SPY_PERMNO)].copy()
    stocks["return_status"] = ciz_return_status(stocks, previous)
    return (
        stocks,
        sessions,
        previous,
        {"study_extract": meta, "verified_daily_shards": len(shards)},
    )


def security_evidence(identity, stocks, sessions, previous):
    verified = stocks.loc[stocks.return_status.eq("observed")]
    regular_trade = stocks.loc[
        stocks.dlyvol.gt(0)
        & stocks.dlyprcflg.eq("TR")
        & stocks.conditionaltype.eq("RW")
        & stocks.tradingstatusflg.eq("A")
    ]
    grouped = stocks.groupby("permno")
    result = identity.join(grouped.dlycaldt.agg(first_record="min", last_record="max"))
    # Count absent rows inside each observed life separately from pre-entry and post-exit days.
    positions = pd.Series(np.arange(len(sessions)), index=sessions)
    first = result.first_record.map(positions)
    last = result.last_record.map(positions)
    result["absent_sessions_inside_observed_life"] = last - first + 1 - grouped.size()
    result = result.join(
        verified.groupby("permno").dlycaldt.agg(
            first_verified_return="min", last_verified_return="max"
        )
    )
    result["downloaded_permno"] = grouped.permno.first()
    result["last_positive_volume"] = (
        stocks.loc[stocks.dlyvol.gt(0)].groupby("permno").dlycaldt.max()
    )
    result["last_regular_trade_record"] = regular_trade.groupby("permno").dlycaldt.max()
    result["record_at_end"] = result.index.isin(
        stocks.loc[stocks.dlycaldt.eq(sessions[-1]), "permno"]
    )
    terminal = stocks.loc[stocks.dlydelflg.eq("Y")].set_index("permno")
    require(
        terminal.index.is_unique,
        "Multiple daily delisting flags for one security; reconcile before attributing exits.",
    )
    # StkDelists event/payment dates and corporate cause are not in the daily extract.
    fields = {
        "dlycaldt": "flagged_daily_session",
        "dlyprevdt": "flagged_return_start",
        "dlyret": "flagged_reported_return",
        "dlyretmissflg": "flagged_missing_code",
        "dlyretdurflg": "flagged_duration_code",
        "return_status": "flagged_return_status",
    }
    result = result.join(terminal[list(fields)].rename(columns=fields))
    flagged = result.flagged_daily_session.notna()
    result["exit_cause"] = np.where(flagged, "not supplied", "no daily delisting flag")
    dates = result.loc[flagged]
    gap = (dates.flagged_daily_session - dates.last_regular_trade_record).dt.days
    session_gap = dates.flagged_daily_session.map(
        positions
    ) - dates.last_regular_trade_record.map(positions)
    adjacent = pd.to_datetime(terminal.dlyprevdt).eq(terminal.dlycaldt.map(previous))
    evidence = {
        "securities": len(result),
        "absent_sessions_inside_observed_lives": int(
            result.absent_sessions_inside_observed_life.sum()
        ),
        "at_final_close": int(result.record_at_end.sum()),
        "absent_at_final_close": int((~result.record_at_end).sum()),
        "daily_delisting_rows": len(terminal),
        "distinct_flagged_permnos": int(terminal.index.nunique()),
        "absent_and_flagged": int((~result.record_at_end & flagged).sum()),
        "absent_without_flag": int((~result.record_at_end & ~flagged).sum()),
        "present_and_flagged": int((result.record_at_end & flagged).sum()),
        "flag_is_last_record": int(
            dates.last_record.eq(dates.flagged_daily_session).sum()
        ),
        "last_verified_on_flagged_session": int(
            dates.last_verified_return.eq(dates.flagged_daily_session).sum()
        ),
        "last_verified_before_flagged_session": int(
            dates.last_verified_return.lt(dates.flagged_daily_session).sum()
        ),
        "last_trade_to_flag_in_calendar_days": gap.value_counts()
        .sort_index()
        .to_dict(),
        "last_trade_to_flag_in_sessions": session_gap.value_counts()
        .sort_index()
        .to_dict(),
        "flagged_returns_numeric": int(terminal.dlyret.notna().sum()),
        "flagged_numeric_with_NA_and_adjacent_start": int(
            (terminal.dlyret.notna() & terminal.dlyretmissflg.eq("NA") & adjacent).sum()
        ),
        "flagged_return_statuses": terminal.return_status.value_counts().to_dict(),
        "flagged_codes": terminal.groupby(["dlyretmissflg", "dlyretdurflg"])
        .dlyret.agg(records="size", numeric="count")
        .reset_index()
        .to_dict(orient="records"),
    }
    return result.rename_axis("listed_permno"), evidence


def annual_coverage(stocks, sessions):
    year = stocks.dlycaldt.dt.year
    last = pd.Series(sessions, index=sessions.year).groupby(level=0).max()
    annual = last.rename("last_session").to_frame()
    end_rows = stocks.dlycaldt.eq(year.map(last))
    verified = stocks.return_status.eq("observed")
    for name, mask in {
        "stocks_with_row": pd.Series(True, index=stocks.index),
        "stocks_with_verified_return": verified,
        "year_end_with_row": end_rows,
        "year_end_with_verified_return": end_rows & verified,
        "flagged_securities": stocks.dlydelflg.eq("Y"),
    }.items():
        annual[name] = (
            stocks.loc[mask, "permno"]
            .groupby(year[mask])
            .nunique()
            .reindex(annual.index, fill_value=0)
        )
    annual["cumulative_flagged_securities"] = annual.flagged_securities.cumsum()
    annual["flagged_cause_not_supplied"] = annual.flagged_securities
    return annual.rename_axis("year")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        help="Saved cohort directory including formation/ and study/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Private local output directory (the security CSV contains licensed fields).",
    )
    args = parser.parse_args()
    root = args.input if args.input is not None else data_root() / "cohort_2005_ciz"
    output = (
        args.output
        if args.output is not None
        else project_root() / "reports" / "m3-acquisition"
    )
    identity, formation_clock, evidence = formation_evidence(root)
    stocks, sessions, previous, acquisition = study_records(
        root, identity.index, formation_clock
    )
    securities, exits = security_evidence(identity, stocks, sessions, previous)
    annual = annual_coverage(stocks, sessions)
    inputs = (
        "cohort.parquet",
        "selected_stocks_2005.csv",
        "formation/manifest.json",
        "study/manifest.json",
    )
    summary = (
        evidence
        | acquisition
        | exits
        | {
            "input_sha256": {
                name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in inputs
            },
            "annual_validity_definition": "At least one observed stock total return with a verified one-session interval.",
            "last_trade_definition": "Positive volume with regular-way active status and TR price flag.",
            "exit_date_definition": "DlyCalDt of the flagged daily record. Actual event and payment dates were not extracted.",
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    securities.to_csv(output / "securities.csv")
    annual.to_csv(output / "annual.csv")
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Reconciled {len(securities)} securities across {len(sessions)} sessions. Local outputs: {output}"
    )


if __name__ == "__main__":
    main()
