"""Explicit, bounded WRDS extraction for the fixed 2005 cohort."""

from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, date, datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from finance_data_access import WRDSAdapter, WRDSConfig
from .cohort_io import SPY_PERMNO, load_fixed_cohort, positive_permnos

__all__ = ["extract_cohort", "main"]


FORMATION_DATE = "2005-12-30"
FORMATION_START = "2004-12-01"
STUDY_START = "2005-01-01"
STUDY_END = "2026-01-01"
_FORMATION_DAYS = (
    date.fromisoformat(FORMATION_DATE) - date.fromisoformat(FORMATION_START)
).days + 1
_STUDY_DAYS = (date.fromisoformat(STUDY_END) - date.fromisoformat(STUDY_START)).days
_SNAPSHOT_CAP = 20_000
_HISTORY_CAP = 3_000_000
_DAILY_CAP = 2_700_000
SNAPSHOT_SQL = """
    SELECT permno, permco, dlycaldt, ticker, dlycap, siccd, securitytype,
           securitysubtype, sharetype, issuertype, usincflg, primaryexch,
           conditionaltype, tradingstatusflg, dlydelflg
    FROM crsp.dsf_v2
    WHERE dlycaldt = %s
      AND securitytype = 'EQTY' AND securitysubtype = 'COM' AND sharetype = 'NS'
      AND issuertype IN ('ACOR', 'CORP') AND usincflg = 'Y'
      AND primaryexch IN ('N', 'A', 'Q') AND conditionaltype = 'RW'
      AND tradingstatusflg = 'A' AND dlydelflg = 'N' AND dlycap > 0
    ORDER BY permno
    LIMIT %s
"""
_DAILY_SELECT = """
    SELECT permno, dlycaldt, dlyprevdt, dlyret, dlyvol, dlyprcflg, conditionaltype,
           tradingstatusflg, dlydelflg, dlyretmissflg, dlyretdurflg
    FROM crsp.dsf_v2
"""
HISTORY_SQL = (
    _DAILY_SELECT
    + """
    WHERE permno = ANY(%s) AND dlycaldt >= %s AND dlycaldt <= %s
    ORDER BY permno, dlycaldt
    LIMIT %s
"""
)
DAILY_SQL = (
    _DAILY_SELECT
    + """
    WHERE permno = ANY(%s) AND dlycaldt >= %s AND dlycaldt < %s
    ORDER BY permno, dlycaldt
    LIMIT %s
"""
)
FACTORS_SQL = """
    SELECT date, rf FROM ff.factors_daily
    WHERE date >= %s AND date < %s ORDER BY date
    LIMIT %s
"""
FORMATION_FACTORS_SQL = """
    SELECT date, rf FROM ff.factors_daily
    WHERE date >= %s AND date <= %s ORDER BY date
    LIMIT %s
"""


def _bounded_query(source, sql, params, cap, name):
    # Fetch one sentinel row so an exceeded allowance fails without truncation.
    frame = source.query(sql, params=(*params, cap + 1))
    if len(frame) > cap:
        raise ValueError(f"Unexpected row count for {name} (cap: {cap}).")
    return frame


def _read_batches(source, sql, ids, start, end, folder, *, batch_size, row_cap, days):
    folder.mkdir()
    row_count = 0
    for offset in range(0, len(ids), batch_size):
        batch = ids[offset : offset + batch_size]
        cap = min(len(batch) * days, row_cap - row_count)
        frame = _bounded_query(source, sql, (batch, start, end), cap, folder.name)
        row_count += len(frame)
        frame.to_parquet(folder / f"{offset:05d}.parquet", index=False)
    return row_count


def _formation(source, output):
    snapshot = _bounded_query(
        source, SNAPSHOT_SQL, (FORMATION_DATE,), _SNAPSHOT_CAP, "snapshot"
    )
    if snapshot.empty or "permno" not in snapshot.columns:
        raise ValueError("Unexpected WRDS formation snapshot.")
    ids = positive_permnos(snapshot["permno"], "The formation snapshot")
    if not ids.is_unique:
        raise ValueError("The formation snapshot requires unique PERMNOs.")
    snapshot.to_parquet(output / "snapshot.parquet", index=False)
    market = _bounded_query(
        source,
        HISTORY_SQL,
        ([SPY_PERMNO], FORMATION_START, FORMATION_DATE),
        _FORMATION_DAYS,
        "formation market",
    )
    market[["dlycaldt"]].to_parquet(output / "calendar.parquet", index=False)
    market.to_parquet(output / "market.parquet", index=False)
    history_rows = _read_batches(
        source,
        HISTORY_SQL,
        ids.tolist(),
        FORMATION_START,
        FORMATION_DATE,
        output / "history",
        batch_size=200,
        row_cap=_HISTORY_CAP,
        days=_FORMATION_DAYS,
    )
    factors = _bounded_query(
        source,
        FORMATION_FACTORS_SQL,
        (FORMATION_START, FORMATION_DATE),
        _FORMATION_DAYS,
        "formation factors",
    )
    factors.to_parquet(output / "factors.parquet", index=False)
    return {
        "date_bounds": [FORMATION_START, FORMATION_DATE],
        "inclusive_end": True,
        "queries": {
            "snapshot": SNAPSHOT_SQL,
            "calendar_and_history": HISTORY_SQL,
            "factors": FORMATION_FACTORS_SQL,
        },
        "rows": {
            "snapshot": len(snapshot),
            "calendar": len(market),
            "market": len(market),
            "factors": len(factors),
            "history": history_rows,
        },
    }


def _study(source, output, cohort):
    ids = cohort["permno"].tolist()
    cohort.to_parquet(output / "cohort.parquet", index=False)
    daily_rows = _read_batches(
        source,
        DAILY_SQL,
        sorted([*ids, SPY_PERMNO]),
        STUDY_START,
        STUDY_END,
        output / "daily",
        batch_size=30,
        row_cap=_DAILY_CAP,
        days=_STUDY_DAYS,
    )
    factors = _bounded_query(
        source, FACTORS_SQL, (STUDY_START, STUDY_END), _STUDY_DAYS, "factors"
    )
    factors.to_parquet(output / "factors.parquet", index=False)
    return {
        "date_bounds": [STUDY_START, STUDY_END],
        "inclusive_end": False,
        "queries": {"daily": DAILY_SQL, "factors": FACTORS_SQL},
        "rows": {"cohort": len(ids), "daily": daily_rows, "factors": len(factors)},
    }


def _wrds_source(env_file):
    config = WRDSConfig.from_env(env_file=env_file)
    if not config.statement_timeout_ms:
        config = replace(config, statement_timeout_ms=60_000)
    return WRDSAdapter(config)


def _require_new_output(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")


def extract_cohort(phase, output, *, cohort_file=None, env_file=None, source=None):
    """Write a bounded formation or fixed-membership study extract to a new directory.

    A supplied source is a caller-managed, open WRDS-compatible query interface.
    Otherwise the function owns the WRDS adapter. Both paths use the same queries,
    staging, and returned manifest. Local inputs are validated before connecting.
    """
    output = Path(output)
    _require_new_output(output)
    if phase not in {"formation", "study"}:
        raise ValueError("Choose the formation or study phase.")
    if phase == "study" and cohort_file is None:
        raise ValueError("Study requires --cohort with the saved membership Parquet.")
    if phase == "formation" and cohort_file is not None:
        raise ValueError("--cohort applies only to the study phase.")
    if source is not None and env_file is not None:
        raise ValueError("Supply an open source or an environment file.")
    cohort = load_fixed_cohort(cohort_file) if phase == "study" else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staging = Path(temp) / "extract"
        staging.mkdir()
        connection = _wrds_source(env_file) if source is None else nullcontext(source)
        with connection as reader:
            result = (
                _formation(reader, staging)
                if phase == "formation"
                else _study(reader, staging, cohort)
            )
        result.update(
            extracted_at_utc=datetime.now(UTC).isoformat(), spy_permno=SPY_PERMNO
        )
        (staging / "manifest.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        _require_new_output(output)
        staging.rename(output)
    return result


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("formation", "study"))
    parser.add_argument(
        "output", type=Path, help="New directory for the completed extract."
    )
    parser.add_argument(
        "--env-file", type=Path, help="Read credentials from this file."
    )
    parser.add_argument(
        "--cohort", type=Path, help="Selected cohort Parquet for the study phase."
    )
    args = parser.parse_args(argv)
    try:
        result = extract_cohort(
            args.phase, args.output, cohort_file=args.cohort, env_file=args.env_file
        )
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["rows"], sort_keys=True))


if __name__ == "__main__":
    main()
