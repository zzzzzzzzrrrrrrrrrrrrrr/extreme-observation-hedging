"""Form a fixed CRSP cohort and audit the coverage of its selected securities."""

from numbers import Integral

import numpy as np
import pandas as pd

from .ciz import SINGLE_SESSION_RETURN_FLAGS, ciz_dates, ciz_numeric
from .cohort_io import SPY_PERMNO, positive_permnos
from hedging.observations import ObservationHistory, PairSelection

__all__ = [
    "formation_eligible_pool",
    "select_cohort",
    "cohort_composition",
    "audit_fixed_membership",
    "formation_coverage",
    "cohort_coverage",
]


_FORMATION_COLUMNS = (
    "permno",
    "dlycaldt",
    "ticker",
    "dlycap",
    "siccd",
    "securitytype",
    "securitysubtype",
    "sharetype",
    "issuertype",
    "usincflg",
    "primaryexch",
    "conditionaltype",
    "tradingstatusflg",
    "dlydelflg",
)
_HISTORY_COLUMNS = (
    "permno",
    "dlycaldt",
    "dlyret",
    "dlyvol",
    "conditionaltype",
    "tradingstatusflg",
    "dlydelflg",
    "dlyretdurflg",
)
_COVERAGE_COLUMNS = ("permno", "dlycaldt", "dlyret", "dlydelflg")


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {', '.join(sorted(missing))}."
        )


def _sessions(calendar) -> pd.DatetimeIndex:
    sessions = ciz_dates(calendar)
    if sessions.empty or sessions.has_duplicates:
        raise ValueError("The trading calendar must contain unique session dates.")
    return sessions.sort_values()


def _member_ids(frame, name):
    _require_columns(frame, ("permno",), name)
    ids = positive_permnos(frame["permno"], name)
    if ids.empty or not ids.is_unique:
        raise ValueError(f"{name} must contain unique PERMNOs.")
    return ids


def _positive_count(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 1


def _formation_sessions(calendar, formation_date, lookback_sessions):
    formation = ciz_dates([formation_date])[0]
    sessions = _sessions(calendar)
    trailing = sessions[sessions <= formation]
    if lookback_sessions is not None:
        if not _positive_count(lookback_sessions):
            raise ValueError("The lookback must be a positive number of sessions.")
        trailing = trailing[-lookback_sessions:]
    if (
        trailing.empty
        or trailing[-1] != formation
        or (lookback_sessions is not None and len(trailing) != lookback_sessions)
    ):
        raise ValueError(
            "The calendar must cover the formation date and its full lookback."
        )
    return trailing


def _rows_on_sessions(frame, columns, sessions, name) -> pd.DataFrame:
    _require_columns(frame, columns, name)
    dates = ciz_dates(frame["dlycaldt"])
    in_period = (dates >= sessions[0]) & (dates <= sessions[-1])
    rows = frame.loc[in_period, list(columns)].copy()
    rows["dlycaldt"] = dates[in_period]
    if not rows["dlycaldt"].isin(sessions).all():
        raise ValueError(
            f"{name} contains dates outside the supplied trading calendar."
        )
    rows["permno"] = positive_permnos(rows["permno"], name)
    if rows.duplicated(["permno", "dlycaldt"]).any():
        raise ValueError(f"{name} contains repeated PERMNO/date observations.")
    return rows


def _regular_way(rows: pd.DataFrame) -> pd.Series:
    return (
        rows["conditionaltype"].eq("RW")
        & rows["tradingstatusflg"].eq("A")
        & rows["dlydelflg"].eq("N")
    )


def _returns(series: pd.Series) -> pd.Series:
    values = ciz_numeric(series, "dlyret")
    if (values.notna() & (~np.isfinite(values) | values.lt(-1))).any():
        raise ValueError(
            "CRSP dlyret must be a simple return in decimal units or missing."
        )
    return values


def formation_eligible_pool(
    snapshot: pd.DataFrame,
    history: pd.DataFrame,
    calendar,
    *,
    formation_date: str = "2005-12-30",
    lookback_sessions: int = 252,
    min_return_days: int = 200,
    min_trading_days: int = 200,
) -> pd.DataFrame:
    """Return all eligible ordinary US shares ranked by capitalization and PERMNO.

    ``snapshot`` must come from the full formation-date candidate universe.
    ``history`` supplies daily CIZ data for those candidates. ``calendar`` is
    an independently supplied sequence of market sessions. In the inclusive
    lookback ending at formation, count regular-way, active, non-delisting
    sessions with a single-session return and sessions with positive volume.

    Preserve formation SIC and the two historical eligibility counts for all
    qualifying securities, including those outside the saved cohort.
    """
    if not all(
        _positive_count(count)
        for count in (lookback_sessions, min_return_days, min_trading_days)
    ):
        raise ValueError("Lookback and eligibility counts must be positive integers.")
    if max(min_return_days, min_trading_days) > lookback_sessions:
        raise ValueError(
            "Eligibility counts cannot exceed the number of lookback sessions."
        )

    trailing = _formation_sessions(calendar, formation_date, lookback_sessions)

    columns = _FORMATION_COLUMNS + (("permco",) if "permco" in snapshot.columns else ())
    candidates = _rows_on_sessions(snapshot, columns, trailing[-1:], "Snapshot")
    if candidates.empty:
        raise ValueError("The snapshot contains no rows for the formation date.")
    candidates["dlycap"] = ciz_numeric(candidates["dlycap"], "dlycap")
    eligible_listing = (
        candidates["securitytype"].eq("EQTY")
        & candidates["securitysubtype"].eq("COM")
        & candidates["sharetype"].eq("NS")
        & candidates["issuertype"].isin(["ACOR", "CORP"])
        & candidates["usincflg"].eq("Y")
        & candidates["primaryexch"].isin(["N", "A", "Q"])
        & _regular_way(candidates)
        & np.isfinite(candidates["dlycap"])
        & candidates["dlycap"].gt(0)
    )
    candidates = candidates.loc[eligible_listing]

    daily = _rows_on_sessions(
        history, _HISTORY_COLUMNS, trailing, "Pre-formation history"
    )
    if not trailing.isin(daily["dlycaldt"]).all():
        raise ValueError(
            "The pre-formation history omits entire sessions in the lookback."
        )
    active = daily.loc[
        _regular_way(daily) & daily["permno"].isin(candidates["permno"])
    ].copy()
    volume = ciz_numeric(active["dlyvol"], "dlyvol")
    active["return_days"] = _returns(active["dlyret"]).notna() & active[
        "dlyretdurflg"
    ].isin(SINGLE_SESSION_RETURN_FLAGS)
    active["trading_days"] = np.isfinite(volume) & volume.gt(0)
    counts = active.groupby("permno")[["return_days", "trading_days"]].sum()
    eligible = candidates.join(counts, on="permno", how="inner")
    return eligible.loc[
        eligible["return_days"].ge(min_return_days)
        & eligible["trading_days"].ge(min_trading_days)
    ].sort_values(["dlycap", "permno"], ignore_index=True)


def select_cohort(
    snapshot: pd.DataFrame,
    history: pd.DataFrame,
    calendar,
    *,
    formation_date: str = "2005-12-30",
    target_size: int = 500,
    lookback_sessions: int = 252,
    min_return_days: int = 200,
    min_trading_days: int = 200,
    seed: int = 2005,
) -> pd.DataFrame:
    """Reproduce the historical size-stratified selection procedure.

    Split eligible capitalization ranks into up to five nearly equal strata
    and draw without replacement in each stratum. Stratum 1 is the smallest.
    The study and its audit use the saved membership.
    """
    if not _positive_count(target_size):
        raise ValueError("Target size must be a positive integer.")
    eligible = formation_eligible_pool(
        snapshot,
        history,
        calendar,
        formation_date=formation_date,
        lookback_sessions=lookback_sessions,
        min_return_days=min_return_days,
        min_trading_days=min_trading_days,
    )
    if len(eligible) < target_size:
        raise ValueError(
            f"Only {len(eligible)} eligible securities for a target of {target_size}."
        )

    generator = np.random.default_rng(seed)
    stratum_count = min(5, target_size)
    base_draw, extra = divmod(target_size, stratum_count)
    strata = np.array_split(eligible.index.to_numpy(), stratum_count)
    sample = []
    for stratum, members in enumerate(strata, start=1):
        draw = base_draw + int(stratum <= extra)
        chosen = generator.choice(members, size=draw, replace=False)
        sample.append(
            eligible.loc[sorted(chosen)].assign(
                size_stratum=stratum, stratum_eligible=len(members)
            )
        )
    return pd.concat(sample, ignore_index=True)


def cohort_composition(cohort: pd.DataFrame) -> pd.DataFrame:
    """Count selected securities by size stratum and formation-date SIC major group."""
    _require_columns(cohort, ("siccd", "size_stratum"), "Cohort")
    return (
        cohort.assign(sic_major_group=_sic_major_group(cohort["siccd"]))
        .groupby(["size_stratum", "sic_major_group"], dropna=False)
        .size()
        .rename("securities")
        .reset_index()
    )


def _sic_major_group(sic):
    return ciz_numeric(sic, "siccd").floordiv(100).astype("Int64")


def _formation_members(saved_cohort, eligible_pool, formation):
    members = _member_ids(saved_cohort, "Saved cohort")
    pool_ids = _member_ids(eligible_pool, "Eligible pool")
    if pool_ids.eq(SPY_PERMNO).any():
        raise ValueError(
            "The eligible stock pool must exclude the SPY hedge instrument."
        )
    _require_columns(eligible_pool, ("dlycaldt",), "Eligible pool")
    if not (ciz_dates(eligible_pool["dlycaldt"]) == formation).all():
        raise ValueError("Eligible pool records must come from the formation date.")
    if (
        "dlycaldt" in saved_cohort
        and not (ciz_dates(saved_cohort["dlycaldt"]) == formation).all()
    ):
        raise ValueError("Saved cohort membership must come from the formation date.")
    if not members.isin(pool_ids).all():
        raise ValueError(
            "The saved cohort contains PERMNOs outside the formation eligible pool."
        )
    return members, pool_ids


def audit_fixed_membership(
    saved_cohort: pd.DataFrame,
    eligible_pool: pd.DataFrame,
    *,
    formation_date: str = "2005-12-30",
    recorded_membership: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Reconcile the saved 500 PERMNOs with a separately reconstructed eligible pool.

    Supply the full output of ``formation_eligible_pool``. Rank by capitalization
    and PERMNO, assigning any remainder to the smallest strata. Verify 100
    saved members per stratum and compare any saved formation metadata used
    by the coverage audit. When supplied, the separately retained membership
    table must record exactly the same PERMNOs, in any order. Return every
    eligible security and its membership.
    """
    formation = ciz_dates([formation_date])[0]
    members, pool_ids = _formation_members(saved_cohort, eligible_pool, formation)
    if len(members) != 500:
        raise ValueError("The fixed cohort requires 500 distinct stock PERMNOs.")
    if recorded_membership is not None:
        recorded = _member_ids(recorded_membership, "Separately recorded membership")
        if len(recorded) != len(members) or not members.isin(recorded).all():
            raise ValueError(
                "The saved cohort and separately recorded membership must contain the same 500 PERMNOs."
            )
    _require_columns(
        eligible_pool, ("dlycap", "return_days", "trading_days"), "Eligible pool"
    )
    cap = ciz_numeric(eligible_pool["dlycap"], "dlycap")
    if not (np.isfinite(cap) & cap.gt(0)).fillna(False).all():
        raise ValueError("Eligible pool dlycap must be finite and positive.")
    ranked = eligible_pool.assign(permno=pool_ids, dlycap=cap).sort_values(
        ["dlycap", "permno"], ignore_index=True
    )
    base_size, remainder = divmod(len(ranked), 5)
    strata = np.arange(1, 6)
    sizes = base_size + (strata <= remainder)
    ranked["size_rank"] = np.arange(1, len(ranked) + 1)
    ranked["size_stratum"] = np.repeat(strata, sizes)
    ranked["stratum_eligible"] = np.repeat(sizes, sizes)
    ranked["in_saved_cohort"] = ranked["permno"].isin(members)
    quotas = ranked.groupby("size_stratum")["in_saved_cohort"].sum()
    if not quotas.eq(100).all():
        raise ValueError(
            "The fixed cohort requires 100 selected members in each ranked stratum."
        )

    # Align by identity. Neither the order of the saved file nor its stored
    # grouping and counts define the checks above.
    saved = saved_cohort.set_index(members)
    expected = ranked.set_index("permno").loc[members]
    for field in (
        "size_rank",
        "size_stratum",
        "stratum_eligible",
        "return_days",
        "trading_days",
        "dlycap",
        "siccd",
        "permco",
    ):
        if field not in saved:
            continue
        _require_columns(expected, (field,), "Eligible pool")
        # Object comparison also distinguishes int64 values above 2**53 from
        # an inexact float stored in an archived copy.
        actual = ciz_numeric(saved[field], field).astype(object)
        reference = ciz_numeric(expected[field], field).astype(object)
        known = reference.notna()
        if (
            not actual.notna().equals(known)
            or not actual[known].eq(reference[known]).all()
        ):
            raise ValueError(
                f"Saved cohort {field} disagrees with the independently reconstructed eligible pool."
            )
    return ranked


def formation_coverage(
    saved_cohort: pd.DataFrame,
    eligible_pool: pd.DataFrame,
    observations: ObservationHistory,
    *,
    formation_date: str = "2005-12-30",
    lookback_sessions: int | None = None,
    min_paired_sessions: int,
    pair_selection: PairSelection,
) -> pd.DataFrame:
    """Audit the saved draw against every eligible security at the formation close.

    Supply the saved membership and the formation-dated eligible pool with
    PERMNO, SIC and dlycaldt. Each output row is an eligible security, with an
    indicator for membership. For industry counts, group by sic_major_group
    with dropna=False, counting rows and summing in_saved_cohort.

    Use the last lookback_sessions market sessions ending at formation, or the
    entire supplied calendar through formation if omitted. The descriptive
    Pearson correlation pairs stock and identified SPY single-session *excess*
    returns using facts available by the formation close and the specified
    terminal-state selection.
    Stock record counts include published invalid, missing and terminal rows.
    Stock and paired return availability counts include observed terminals.
    The selected pair count and recorded rule determine correlation support.
    The common market count is computed once.

    Supply the required paired-session count explicitly. Preserve undefined
    correlations (including constant returns) and securities with missing
    history, so any later subgroup cutoffs can be fixed on formation data.
    """
    if not _positive_count(min_paired_sessions) or min_paired_sessions < 2:
        raise ValueError("A correlation requires at least two paired sessions.")
    if observations.market_id != SPY_PERMNO:
        raise ValueError(
            f"A stock–SPY correlation requires SPY PERMNO {SPY_PERMNO} as the identified market."
        )
    sessions = _formation_sessions(
        observations.calendar.sessions, formation_date, lookback_sessions
    )
    formation = sessions[-1]
    members, pool_ids = _formation_members(saved_cohort, eligible_pool, formation)
    _require_columns(eligible_pool, ("siccd",), "Eligible pool")
    result = pd.DataFrame(
        {
            "permno": pool_ids,
            "sic_major_group": _sic_major_group(eligible_pool["siccd"]),
            "in_saved_cohort": pool_ids.isin(members),
        }
    ).set_index("permno")
    result["window_start"] = sessions[0]
    result["formation_date"] = formation
    result["calendar_sessions"] = len(sessions)
    result["min_paired_sessions"] = min_paired_sessions
    for name in (
        "stock_terminal",
        "stock_unknown",
        "market_terminal",
        "market_unknown",
    ):
        result[f"pair_{name}"] = getattr(pair_selection, name)

    reported_ids = observations.series_ids
    obs_ids = positive_permnos(reported_ids, "Observation population")
    if not obs_ids.is_unique:
        raise ValueError("The observation population must identify distinct PERMNOs.")
    id_lookup = pd.Series(obs_ids.to_numpy(), index=reported_ids)
    covered_ids = id_lookup[id_lookup.isin(pool_ids)]
    vintage = observations.at_close(formation)
    rows = vintage.loc[
        vintage["session"].isin(sessions)
        & vintage["series_id"].isin(covered_ids.index),
        [
            "series_id",
            "stock_status",
            "stock_excess",
            "market_excess",
            "is_terminal",
            "market_is_terminal",
            "paired_return_available",
        ],
    ].copy()
    market = observations.market_at_close(formation)
    result["market_return_sessions"] = market.loc[
        market["session"].isin(sessions), "market_excess"
    ].count()
    rows["permno"] = rows["series_id"].map(covered_ids)
    rows["stock_record"] = rows["stock_status"].ne("absent")
    rows["pair_selected"] = pair_selection.mask(rows)
    counts = rows.groupby("permno").agg(
        stock_record_sessions=("stock_record", "sum"),
        stock_return_sessions=("stock_excess", "count"),
        terminal_sessions=("is_terminal", "sum"),
        paired_return_sessions=("paired_return_available", "sum"),
        paired_sessions=("pair_selected", "sum"),
    )
    result[counts.columns] = counts.reindex(result.index, fill_value=0).astype(int)
    pairs = rows.loc[rows["pair_selected"], ["permno", "stock_excess", "market_excess"]]
    result["stock_spy_correlation"] = np.nan
    if not pairs.empty:
        corr = pairs.groupby("permno")[["stock_excess", "market_excess"]].corr(
            min_periods=min_paired_sessions
        )
        result["stock_spy_correlation"] = corr.xs("stock_excess", level=1)[
            "market_excess"
        ]
    result["correlation_status"] = np.select(
        [
            ~result.index.isin(obs_ids),
            result["stock_record_sessions"].eq(0),
            result["paired_sessions"].eq(0),
            result["paired_sessions"].lt(min_paired_sessions),
            result["stock_spy_correlation"].isna(),
        ],
        [
            "history_not_supplied",
            "no_stock_records",
            "no_eligible_pairs",
            "insufficient_history",
            "undefined_correlation",
        ],
        default="available",
    )
    return result.sort_index().reset_index()


def cohort_coverage(
    cohort: pd.DataFrame,
    daily: pd.DataFrame,
    calendar,
) -> pd.DataFrame:
    """Report raw data availability by PERMNO and year for a fixed cohort.

    Supply the full calendar for the evaluation period or slice of interest.
    Members with zero rows remain in the output. Absent sessions, rows with a
    missing return, and rows with a CRSP delisting-return flag are separate
    counts. A session with a delisting return is counted once as a return if
    CIZ supplies ``dlyret``. This report measures coverage against the calendar
    and does not infer listing status from missing observations.
    """
    permnos = _member_ids(cohort, "Cohort")
    sessions = _sessions(calendar)
    session_counts = pd.Series(sessions.year).value_counts(sort=False)
    coverage_index = pd.MultiIndex.from_product(
        [permnos.sort_values(), session_counts.index], names=["permno", "year"]
    )

    rows = _rows_on_sessions(daily, _COVERAGE_COLUMNS, sessions, "Daily coverage data")
    rows = rows.loc[rows["permno"].isin(permnos)].copy()
    rows["year"] = rows["dlycaldt"].dt.year
    rows["has_return"] = _returns(rows["dlyret"]).notna()
    rows["has_delisting_flag"] = rows["dlydelflg"].eq("Y").fillna(False)
    rows["has_delisting_return"] = rows["has_delisting_flag"] & rows["has_return"]
    summary = (
        rows.groupby(["permno", "year"])
        .agg(
            observed_rows=("dlycaldt", "size"),
            observed_returns=("has_return", "sum"),
            delisting_rows=("has_delisting_flag", "sum"),
            delisting_returns=("has_delisting_return", "sum"),
            first_row_date=("dlycaldt", "min"),
            last_row_date=("dlycaldt", "max"),
        )
        .reindex(coverage_index)
        .reset_index()
    )
    count_columns = [
        "observed_rows",
        "observed_returns",
        "delisting_rows",
        "delisting_returns",
    ]
    summary[count_columns] = summary[count_columns].fillna(0).astype(int)
    summary["calendar_sessions"] = summary["year"].map(session_counts)
    summary["missing_returns"] = summary["observed_rows"] - summary["observed_returns"]
    summary["absent_sessions"] = summary["calendar_sessions"] - summary["observed_rows"]
    return summary
