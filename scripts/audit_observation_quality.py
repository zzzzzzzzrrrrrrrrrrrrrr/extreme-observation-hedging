"""Audit saved CIZ observations and date coverage without opening a data provider."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hedging.real_data.ciz import ciz_return_status
from hedging.real_data.cohort_io import SPY_PERMNO, load_fixed_cohort


KEY = ["permno", "dlycaldt"]
# The proposed splits in docs/research-design.md. Only coverage is measured.
PERIODS = {
    "initialization": (2005, 2005),
    "development": (2006, 2014),
    "validation": (2015, 2019),
    "final": (2020, 2025),
}


def key_quality(frame, keys):
    """Check across shards and inspect all columns on every repeated key."""
    repeats = frame.loc[frame.duplicated(keys, keep=False)]
    distinct = repeats.drop_duplicates()
    conflicts = distinct.loc[distinct.duplicated(keys, keep=False), keys]
    return {
        "rows": len(frame),
        "null_key_rows": int(frame[keys].isna().any(axis=1).sum()),
        "duplicate_keys": len(repeats[keys].drop_duplicates()),
        "excess_key_rows": int(repeats.duplicated(keys).sum()),
        "exact_duplicate_excess_rows": len(repeats) - len(distinct),
        "conflicting_keys": len(conflicts.drop_duplicates()),
    }


def check_before_dedup(path, retained):
    """Read the optional before-image as is. Compare every retained field."""
    original = pd.read_parquet(path)
    result = key_quality(original, KEY)
    result["same_columns"] = set(original.columns) == set(retained.columns)
    result["exact_dedup_reproduces_retained"] = False
    if result["same_columns"] and not result["conflicting_keys"]:
        cols = retained.columns
        unique = original[cols].drop_duplicates().sort_values(KEY, ignore_index=True)
        after = retained.sort_values(KEY, ignore_index=True)
        result["exact_dedup_reproduces_retained"] = unique.equals(after)
    return result


def compare_early_cache(directory, daily, factors, members):
    """Bound comparisons to actual common securities and acquisition dates."""
    manifest = json.loads((directory / "manifest.json").read_text())["queries"]
    early = pd.read_csv(
        directory / manifest["crsp_daily_2006_2025"]["file"],
        float_precision="round_trip",
        keep_default_na=False,
        na_values=[""],
    )
    early_rf = pd.read_csv(
        directory / manifest["ff_daily_2006_2025"]["file"], float_precision="round_trip"
    )
    early["dlycaldt"] = pd.to_datetime(early.dlycaldt)
    early_rf["date"] = pd.to_datetime(early_rf.date)
    early_keys = key_quality(early, KEY)
    rf_keys = key_quality(early_rf, ["date"])
    result = {
        "securities": early.permno.nunique(),
        "cohort_members_in_common": early.loc[
            early.permno.isin(members), "permno"
        ].nunique(),
        "daily_keys": early_keys,
        "rf_keys": rf_keys,
    }
    if any(
        item["null_key_rows"] or item["duplicate_keys"]
        for item in [early_keys, rf_keys]
    ):
        raise ValueError(f"Earlier cache has nonunique or missing keys: {result}")
    early_members = early.loc[early.permno.isin(members)]
    ticker_counts = early_members.groupby("permno").ticker.nunique()
    result["common_cohort_members_with_multiple_recorded_tickers"] = int(
        ticker_counts.gt(1).sum()
    )
    ids = set(daily.permno).intersection(early.permno)
    overlap = daily.permno.isin(ids) & daily.dlycaldt.between(
        early.dlycaldt.min(), early.dlycaldt.max()
    )
    common = ["dlyret", "dlyvol", "tradingstatusflg", "dlydelflg"]
    left = daily.loc[overlap].set_index(KEY)[common]
    right = early.loc[early.permno.isin(ids)].set_index(KEY)[common]
    shared = left.index.intersection(right.index)
    result["common_keys_including_spy"] = len(shared)
    result["study_only_keys_in_comparison"] = len(left.index.difference(right.index))
    result["early_only_keys_in_comparison"] = len(right.index.difference(left.index))
    a, b = left.loc[shared], right.loc[shared]
    result["different_common_values"] = (
        (~(a.eq(b) | (a.isna() & b.isna()))).sum().to_dict()
    )
    a_rf = factors.set_index("date").rf
    b_rf = early_rf.set_index("date").rf
    common_dates = a_rf.index.intersection(b_rf.index)
    result["rf_common_dates"] = len(common_dates)
    result["rf_early_dates_missing_in_study"] = len(b_rf.index.difference(a_rf.index))
    result["rf_different_common_values"] = int(
        a_rf.loc[common_dates].ne(b_rf.loc[common_dates]).sum()
    )
    return result


def compare_rf_units(archived, benchmark, *, unit, version, decimal_atol):
    """Reconcile a separately documented daily RF sample on development dates."""
    if unit not in {"percent", "decimal"} or not version or not version.strip():
        raise ValueError("Supply the external release identity and its documented unit")
    if not np.isfinite(decimal_atol) or decimal_atol < 0:
        raise ValueError("Supply a decimal tolerance matching the source precision")
    values = benchmark[["date", "rf"]].copy()
    values["date"] = pd.to_datetime(values.date, errors="raise")
    start, end = PERIODS["development"]
    if (
        len(values) < 2
        or values.date.isna().any()
        or not values.date.is_unique
        or not values.date.dt.year.between(start, end).all()
    ):
        raise ValueError("Supply distinct development dates for the RF unit comparison")
    source = archived[["date", "rf"]].copy()
    source["date"] = pd.to_datetime(source.date)
    match = values.merge(
        source,
        on="date",
        how="left",
        validate="one_to_one",
        suffixes=("_benchmark", "_archived"),
    )
    expected = pd.to_numeric(match.rf_benchmark).to_numpy(dtype=float)
    supplied = pd.to_numeric(match.rf_archived).to_numpy(dtype=float)
    if not np.isfinite(expected).all() or not np.isfinite(supplied).all():
        raise ValueError("Missing or nonfinite RF on a requested verification date")
    expected = expected / 100 if unit == "percent" else expected
    errors = {
        name: float(np.abs(supplied / divisor - expected).max())
        for name, divisor in (("decimal", 1), ("percent", 100))
    }
    matches = [name for name, error in errors.items() if error <= decimal_atol]
    discriminates = len(matches) == 1 and np.any(expected != 0)
    return dict(
        benchmark_version=version,
        benchmark_unit=unit,
        decimal_atol=decimal_atol,
        dates=len(match),
        nonzero_dates=int(np.count_nonzero(expected)),
        max_absolute_error=errors,
        supported_archived_unit=matches[0] if discriminates else None,
        status="matched" if discriminates else "ambiguous" if matches else "mismatch",
    )


def period_coverage(stocks, market, factors, sessions, members):
    """Count verified same-interval pairs before any estimator selection policy."""
    observed_market = market.loc[market.status.eq("observed"), "dlycaldt"]
    # Coverage is independent of RF scale only when the return domain agrees.
    if factors.rf.between(-100, -1, inclusive="left").any():
        raise ValueError("RF return validity depends on its unverified scale.")
    rf_dates = factors.loc[np.isfinite(factors.rf) & factors.rf.ge(-1), "date"]
    paired = (
        stocks.status.eq("observed")
        & stocks.dlycaldt.isin(observed_market)
        & stocks.dlycaldt.isin(rf_dates)
    )
    # Lifetimes are bounds of records in this extract, not listing/effective delist dates.
    life = stocks.groupby("permno").dlycaldt.agg(["min", "max"]).reindex(members)
    present_life = life.dropna()
    first = sessions.get_indexer(present_life["min"])
    last = sessions.get_indexer(present_life["max"])
    result = []
    for role, (start, end) in PERIODS.items():
        dates = sessions[(sessions.year >= start) & (sessions.year <= end)]
        if dates.empty:
            raise ValueError(f"No factor calendar for {role} in {start}–{end}.")
        begin, stop = sessions.get_indexer([dates[0], dates[-1]])
        before = np.clip(first - begin, 0, len(dates)).sum()
        after = np.clip(stop - last, 0, len(dates)).sum()
        unknown = (len(life) - len(present_life)) * len(dates)
        rows = stocks.loc[stocks.dlycaldt.isin(dates)]
        pairs = rows.loc[paired.loc[rows.index]]
        pair_counts = pairs.groupby("permno").size().reindex(members, fill_value=0)
        expected = len(members) * len(dates)
        result.append(
            {
                "period": role,
                "first_session": dates[0].date(),
                "last_session": dates[-1].date(),
                "sessions": len(dates),
                "expected_stock_sessions": expected,
                "stock_records": len(rows),
                "stocks_with_records": rows.permno.nunique(),
                "absent_before_first_record": int(before),
                "absent_after_last_record": int(after),
                "absent_inside_recorded_life": int(
                    expected - len(rows) - before - after - unknown
                ),
                "absent_without_any_recorded_life": unknown,
                "stock_observed": int(rows.status.eq("observed").sum()),
                "stock_missing": int(rows.status.eq("missing").sum()),
                "stock_invalid": int(rows.status.eq("invalid").sum()),
                "stock_non_session": int(rows.status.eq("non_session").sum()),
                "stock_unverified_interval": int(
                    rows.status.eq("unverified_interval").sum()
                ),
                "missing_numeric_stock_returns": int(rows.dlyret.isna().sum()),
                "explicit_nontrading_price_NT": int(rows.dlyprcflg.eq("NT").sum()),
                "p_series_duration": int(
                    rows.dlyretdurflg.str.startswith("P", na=False).sum()
                ),
                "paired_stock_sessions": len(pairs),
                "stocks_with_pairs": pairs.permno.nunique(),
                "minimum_pairs_per_original_stock": int(pair_counts.min()),
                "stocks_with_every_pair": int(pair_counts.eq(len(dates)).sum()),
                "paired_terminal_sessions": int(pairs.dlydelflg.eq("Y").sum()),
                "paired_unknown_terminal_sessions": int(
                    (~pairs.dlydelflg.isin(["Y", "N"])).sum()
                ),
                "stocks_paired_on_last_session": int(
                    pairs.dlycaldt.eq(dates[-1]).sum()
                ),
            }
        )
    return pd.DataFrame(result)


def audit(directory, earlier_cache, before_dedup):
    study, formation = directory / "study", directory / "formation"
    manifest = json.loads((study / "manifest.json").read_text())
    daily = pd.read_parquet(study / "daily")
    factors = pd.read_parquet(study / "factors.parquet")
    calendar = pd.read_parquet(formation / "calendar.parquet")
    members = load_fixed_cohort(directory / "cohort.parquet").permno
    quality = {
        "study_daily": key_quality(daily, KEY),
        "study_factors": key_quality(factors, ["date"]),
        "formation_snapshot": key_quality(
            pd.read_parquet(formation / "snapshot.parquet"), KEY
        ),
        "formation_history": key_quality(pd.read_parquet(formation / "history"), KEY),
        "formation_calendar": key_quality(calendar, ["dlycaldt"]),
    }
    if any(
        item["null_key_rows"] or item["duplicate_keys"] for item in quality.values()
    ):
        raise ValueError(
            f"Resolve ambiguous input keys before evaluating coverage: {quality}"
        )
    if (
        len(daily) != manifest["rows"]["daily"]
        or len(factors) != manifest["rows"]["factors"]
    ):
        raise ValueError("Study row counts disagree with the acquisition manifest.")
    result = {
        "extracted_at_utc": manifest["extracted_at_utc"],
        "key_quality": quality,
        "before_dedup_comparison": None
        if before_dedup is None
        else check_before_dedup(before_dedup, daily),
        "study_daily_fields": list(daily.columns),
        "factor_fields": list(factors.columns),
        "rf_artifact_sha256": hashlib.sha256(
            (study / "factors.parquet").read_bytes()
        ).hexdigest(),
        "rf_field_unit_check": None,
    }
    daily["dlycaldt"] = pd.to_datetime(daily.dlycaldt)
    factors["date"] = pd.to_datetime(factors.date)
    sessions = pd.DatetimeIndex(factors.date).sort_values()
    spy_dates = pd.DatetimeIndex(
        daily.loc[daily.permno.eq(SPY_PERMNO), "dlycaldt"]
    ).sort_values()
    if not sessions.equals(spy_dates) or not daily.dlycaldt.isin(sessions).all():
        raise ValueError(
            "Dated RF, SPY and the panel have inconsistent session coverage."
        )
    dates = pd.DatetimeIndex(calendar.dlycaldt).sort_values()
    preceding = dates[dates < sessions[0]]
    if preceding.empty:
        raise ValueError("Missing market predecessor for the first study interval.")
    previous = pd.Series(sessions, index=sessions).shift()
    previous.iloc[0] = preceding[-1]
    daily["status"] = ciz_return_status(daily, previous)
    stocks = daily.loc[daily.permno.isin(members)]
    market = daily.loc[daily.permno.eq(SPY_PERMNO)]
    if set(daily.permno) != set(members) | {SPY_PERMNO}:
        raise ValueError(
            "Expected stock and SPY identities differ from the retained rows."
        )
    result["market"] = {
        "spy_and_rf_sessions": len(sessions),
        "first_preceding_session": preceding[-1].date().isoformat(),
        "pre_study_formation_calendar_sessions": len(preceding),
        "formation_has_market_file": (formation / "market.parquet").is_file(),
        "formation_has_factor_file": (formation / "factors.parquet").is_file(),
        "spy_predecessor_mismatches": int(
            pd.to_datetime(market.dlyprevdt).ne(market.dlycaldt.map(previous)).sum()
        ),
        "spy_verified_returns": int(market.status.eq("observed").sum()),
        "rf_missing_or_nonfinite": int((~np.isfinite(factors.rf)).sum()),
        "rf_raw_min": float(factors.rf.min()),
        "rf_raw_max": float(factors.rf.max()),
        "rf_field_metadata_keys": [
            key.decode()
            for key in (
                pq.read_schema(study / "factors.parquet").field("rf").metadata or {}
            )
        ],
    }
    result["stock"] = {
        "nonfinite_or_below_minus_one_returns_excluding_null": int(
            (
                (~np.isfinite(stocks.dlyret) | stocks.dlyret.lt(-1))
                & stocks.dlyret.notna()
            ).sum()
        ),
        "volume_missing": int(stocks.dlyvol.isna().sum()),
        "volume_infinite": int(np.isinf(stocks.dlyvol).sum()),
        "volume_zero": int(stocks.dlyvol.eq(0).sum()),
        "negative_or_fractional_finite_volume": int(
            (
                np.isfinite(stocks.dlyvol)
                & (stocks.dlyvol.lt(0) | stocks.dlyvol.mod(1).ne(0))
            ).sum()
        ),
        "flags": {
            key: stocks[key].value_counts(dropna=False).to_dict()
            for key in (
                "tradingstatusflg",
                "dlyprcflg",
                "dlyretmissflg",
                "dlyretdurflg",
                "dlydelflg",
            )
        },
    }
    if earlier_cache is not None:
        result["independent_earlier_extract"] = compare_early_cache(
            earlier_cache, daily, factors, members
        )
    return result, period_coverage(stocks, market, factors, sessions, members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort-dir",
        required=True,
        type=Path,
        help="Saved directory containing study/ and formation/.",
    )
    parser.add_argument(
        "--earlier-cache",
        type=Path,
        help="Separate earlier coverage extract with its original manifest.",
    )
    parser.add_argument(
        "--before-dedup",
        type=Path,
        help="Optional original daily Parquet with the same schema, before any deduplication.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for aggregate coverage reports.",
    )
    parser.add_argument(
        "--rf-reference-csv",
        type=Path,
        help="Independent documented date,rf sample from development only",
    )
    parser.add_argument("--rf-reference-unit", choices=("percent", "decimal"))
    parser.add_argument(
        "--rf-reference-version", help="Dated release and independent source identity"
    )
    parser.add_argument(
        "--rf-decimal-atol",
        type=float,
        help="Rounding tolerance in decimal daily return",
    )
    args = parser.parse_args()
    result, periods = audit(args.cohort_dir, args.earlier_cache, args.before_dedup)
    reference_args = [
        args.rf_reference_csv,
        args.rf_reference_unit,
        args.rf_reference_version,
        args.rf_decimal_atol,
    ]
    if any(x is not None for x in reference_args):
        if any(x is None for x in reference_args):
            parser.error(
                "RF verification requires the CSV, documented unit, version and decimal tolerance"
            )
        result["rf_field_unit_check"] = compare_rf_units(
            pd.read_parquet(args.cohort_dir / "study" / "factors.parquet"),
            pd.read_csv(args.rf_reference_csv),
            unit=args.rf_reference_unit,
            version=args.rf_reference_version,
            decimal_atol=args.rf_decimal_atol,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "quality.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    periods.to_csv(args.output_dir / "periods.csv", index=False)
    print(
        periods[
            [
                "period",
                "sessions",
                "stock_records",
                "paired_stock_sessions",
                "stocks_with_pairs",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
