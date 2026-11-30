"""Align CRSP total returns and risk-free rates to an exchange session calendar."""

from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ciz import ciz_can_trade, ciz_dates, ciz_numeric, ciz_return_status
from .cohort_io import SPY_PERMNO, load_fixed_cohort, positive_permnos
from hedging.observations import (
    ObservationHistory,
    TradingCalendar,
    prepare_observations,
)

__all__ = [
    "CizPreparation",
    "load_study_observations",
    "prepare_ciz_observations",
    "prepare_panel",
]


_CIZ_FIELDS = [
    "dlyprevdt",
    "dlyprcflg",
    "conditionaltype",
    "dlyretmissflg",
    "dlyretdurflg",
]
_DAILY_FIELDS = ["dlycaldt", "dlyret", "dlyvol", "tradingstatusflg", "dlydelflg"]


@dataclass(frozen=True)
class CizPreparation:
    """Observable excess returns and separate return-valuation and trading facts."""

    history: ObservationHistory
    market_facts: pd.DataFrame


def _cohort(stock_ids, market_id):
    stocks = positive_permnos(stock_ids, "The selected cohort")
    market = positive_permnos([market_id], "The hedge instrument").iloc[0]
    if stocks.empty or not stocks.is_unique or stocks.eq(market).any():
        raise ValueError(
            "Select distinct stock PERMNOs and keep SPY outside the cohort."
        )
    return stocks.tolist(), int(market)


def _risk_free(factors, sessions, rf_unit):
    if rf_unit not in ("decimal", "percent"):
        raise ValueError("rf_unit must be 'decimal' or 'percent'.")
    dates = ciz_dates(factors["date"])
    if dates.has_duplicates or not dates.isin(sessions).all():
        raise ValueError(
            "Risk-free dates must be unique and on the supplied session calendar."
        )
    rates = ciz_numeric(factors["rf"], "rf").astype(float)
    if rf_unit == "percent":
        rates = rates / 100
    if (rates.notna() & (~np.isfinite(rates) | rates.lt(-1))).any():
        raise ValueError("Risk-free returns must be finite simple returns or missing.")
    return pd.Series(rates.to_numpy(), index=dates)


def _leg_rows(daily, factors, stocks, market, calendar, rf_unit, *, legacy_cache=False):
    sessions = calendar.sessions
    if not isinstance(sessions, pd.DatetimeIndex):
        raise ValueError("CIZ requires a calendar with date sessions.")
    rates = _risk_free(factors, sessions, rf_unit)
    ids = positive_permnos(daily["permno"], "Daily data")
    selected = ids.isin([*stocks, market])
    fields = _DAILY_FIELDS if legacy_cache else _DAILY_FIELDS + _CIZ_FIELDS
    missing = set(fields).difference(daily.columns)
    if missing:
        raise ValueError(f"Missing daily fields: {', '.join(sorted(missing))}.")
    rows = daily.loc[selected, fields].copy()
    rows["series_id"] = ids.loc[selected]
    rows["dlycaldt"] = ciz_dates(rows["dlycaldt"])
    if rows.duplicated(["series_id", "dlycaldt"]).any():
        raise ValueError("Daily data contains duplicate PERMNO/session keys.")
    if not rows["dlycaldt"].isin(sessions).all():
        raise ValueError(
            "Daily data contains a date outside the supplied session calendar."
        )

    terminal = rows["dlydelflg"].map({"Y": True, "N": False}).astype("boolean")
    terminal_dates = rows.loc[terminal].set_index("series_id")["dlycaldt"]
    if (
        not terminal_dates.index.is_unique
        or rows["dlycaldt"].gt(rows["series_id"].map(terminal_dates)).any()
    ):
        raise ValueError("Daily data contains a PERMNO with records after delisting.")
    rows["dlyret"] = ciz_numeric(rows["dlyret"], "dlyret").astype(float)
    returns = rows["dlyret"]
    if legacy_cache:
        # Pilot compatibility only. The legacy extract has no duration fields.
        usable = (
            np.isfinite(returns) & returns.ge(-1) & rows["dlydelflg"].isin(["Y", "N"])
        )
        total_return = returns.where(usable)
    else:
        previous = pd.Series(sessions, index=sessions).shift()
        previous.iloc[0] = (
            calendar.previous_session
            if calendar.previous_session is not None
            else pd.NaT
        )
        status = ciz_return_status(rows, previous)
        total_return = returns.where(status.eq("observed"))

    leg = pd.DataFrame(
        {
            "series_id": rows["series_id"],
            "session": rows["dlycaldt"],
            "total_return": total_return,
            "is_terminal": terminal,
            "can_trade": ciz_can_trade(rows, legacy_cache=legacy_cache),
        }
    )
    leg["excess_return"] = total_return - leg["session"].map(rates)
    if not legacy_cache:
        leg["status"] = status.mask(
            total_return.notna() & leg["excess_return"].isna(), "missing"
        )
        leg["available_at"] = leg["session"]
    return leg


def _market_facts(legs, stocks, market, sessions):
    index = pd.MultiIndex.from_product(
        [stocks, sessions], names=["series_id", "session"]
    )
    fields = ["can_trade", "total_return"]
    stock_rows = legs.loc[legs["series_id"].ne(market)]
    market_rows = legs.loc[legs["series_id"].eq(market)].set_index("session")
    facts = (
        stock_rows.set_index(["series_id", "session"])[fields]
        .add_prefix("stock_")
        .reindex(index)
    )
    facts = facts.join(
        market_rows[fields].add_prefix("market_"), on="session"
    ).reset_index()

    ends = stock_rows.loc[stock_rows["is_terminal"]].set_index("series_id")["session"]
    facts.loc[facts["session"].ge(facts["series_id"].map(ends)), "stock_can_trade"] = (
        False
    )
    market_ends = market_rows.index[market_rows["is_terminal"]]
    if len(market_ends):
        facts.loc[facts["session"].ge(market_ends[0]), "market_can_trade"] = False
    for prefix in ("stock", "market"):
        facts[f"{prefix}_return_valuation_available"] = facts[
            f"{prefix}_total_return"
        ].notna()
    facts["share_valuation_available"] = False
    return facts


def prepare_ciz_observations(
    daily,
    factors,
    stock_ids,
    *,
    market_id,
    calendar: TradingCalendar,
    rf_unit: str,
) -> CizPreparation:
    """Prepare verified single-session excess returns and separate market facts.

    Supply calendar dates and, when known, the market close before its first
    session. Both return legs use the same previous session and dated RF.
    Specify whether RF contains decimal returns or percentage points. A missing
    RF masks excess returns while retaining independently valued total returns.

    The CIZ and factor extracts have session dates but no publication vintages.
    This adapter assumes their supplied values and flags are known at the close
    of their session. The common history accepts explicitly dated releases.

    Market facts contain one row per (series_id, session). The nullable stock
    and market can_trade flags evaluate the active, regular-way, positive-volume
    trade-close screen. A missing record leaves that screen unknown, while a
    known terminal close and later sessions prohibit a trade. Per-leg total
    returns measure return-based valuation for an existing position. Share-level
    valuation requires additional price, corporate-action and cash information.
    """
    stocks, market = _cohort(stock_ids, market_id)
    legs = _leg_rows(daily, factors, stocks, market, calendar, rf_unit)
    fields = ["session", "excess_return", "status", "available_at", "is_terminal"]
    market_mask = legs["series_id"].eq(market)
    history = prepare_observations(
        calendar,
        stocks,
        legs.loc[~market_mask, ["series_id", *fields]],
        legs.loc[market_mask, fields],
        market_id=market,
    )
    return CizPreparation(
        history, _market_facts(legs, stocks, market, calendar.sessions)
    )


def _study_bounds(directory: Path) -> tuple[date, date]:
    """Read the declared extraction interval and normalize to a half-open range."""
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("spy_permno") != SPY_PERMNO:
        raise ValueError(
            "The study manifest must identify SPY as the hedge instrument."
        )
    bounds = manifest.get("date_bounds")
    inclusive = manifest.get("inclusive_end")
    if (
        not isinstance(bounds, list)
        or len(bounds) != 2
        or not isinstance(inclusive, bool)
    ):
        raise ValueError(
            "The study manifest needs date_bounds and a boolean inclusive_end."
        )
    try:
        start, end = (date.fromisoformat(value) for value in bounds)
        stop = end + timedelta(days=1) if inclusive else end
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid date bounds in the study manifest.") from exc
    if start >= stop:
        raise ValueError("The study manifest must cover a nonempty date range.")
    return start, stop


def load_study_observations(
    directory: str | Path, *, calendar: TradingCalendar, rf_unit: str
) -> CizPreparation:
    """Read the fixed cohort and calendar-bounded rows from a saved study extract."""
    sessions = calendar.sessions
    if not isinstance(sessions, pd.DatetimeIndex):
        raise ValueError("CIZ requires a calendar with date sessions.")
    directory = Path(directory)
    start, end_exclusive = _study_bounds(directory)
    first = sessions[0].date()
    stop = sessions[-1].date() + timedelta(days=1)
    if first < start or stop > end_exclusive:
        raise ValueError(
            f"Requested sessions fall outside study manifest date bounds "
            f"[{start}, {end_exclusive})."
        )
    cohort = load_fixed_cohort(directory / "cohort.parquet")
    daily = pd.read_parquet(
        directory / "daily",
        columns=["permno", *_DAILY_FIELDS, *_CIZ_FIELDS],
        filters=[("dlycaldt", ">=", first), ("dlycaldt", "<", stop)],
    )
    factors = pd.read_parquet(
        directory / "factors.parquet",
        columns=["date", "rf"],
        filters=[("date", ">=", first), ("date", "<", stop)],
    )
    prepared = prepare_ciz_observations(
        daily,
        factors,
        cohort["permno"],
        market_id=SPY_PERMNO,
        calendar=calendar,
        rf_unit=rf_unit,
    )
    # A sliced extract still knows which original members have already exited.
    earlier = pd.read_parquet(
        directory / "daily",
        columns=["permno"],
        filters=[
            ("dlycaldt", ">=", start),
            ("dlycaldt", "<", first),
            ("dlydelflg", "=", "Y"),
        ],
    )
    exited = positive_permnos(earlier["permno"], "Earlier terminal records")
    retained = exited[exited.isin([*cohort["permno"], SPY_PERMNO])]
    if (
        not retained.is_unique
        or positive_permnos(daily["permno"], "Daily data").isin(retained).any()
    ):
        raise ValueError("Saved study contains conflicting records after delisting.")
    facts = prepared.market_facts
    facts.loc[facts.series_id.isin(retained), "stock_can_trade"] = False
    if retained.eq(SPY_PERMNO).any():
        facts.loc[:, "market_can_trade"] = False
    return prepared


def prepare_panel(daily, factors, stock_ids, *, market_id, legacy_cache=False):
    """Build the older EW pilot view using decimal RF and its dated sessions.

    CIZ mode verifies single-session duration even on terminal rows. The first
    RF date has no independently supplied predecessor here. Use the common
    adapter with a calendar predecessor to verify its interval. The older CSV
    cache predates duration and trade-price fields and remains pilot-only.
    """
    stocks, market = _cohort(stock_ids, market_id)
    stocks.sort()
    calendar = TradingCalendar(ciz_dates(factors["date"]).sort_values())
    legs = _leg_rows(
        daily, factors, stocks, market, calendar, "decimal", legacy_cache=legacy_cache
    )
    # The historical EW input has no unknown-exit state. Preserve its original
    # sample here; the common history keeps the independently verified payoff.
    legs["excess_return"] = legs["excess_return"].where(legs["is_terminal"].notna())
    market_rows = legs.loc[legs["series_id"].eq(market)].set_index("session")
    if (
        legacy_cache
        and market_rows["excess_return"].reindex(calendar.sessions).isna().any()
    ):
        raise ValueError(
            "The legacy pilot requires a usable SPY return on every session."
        )
    index = pd.MultiIndex.from_product(
        [stocks, calendar.sessions], names=["permno", "date"]
    )
    stock_rows = legs.loc[legs["series_id"].ne(market)].set_index(
        ["series_id", "session"]
    )
    panel = stock_rows[["excess_return", "can_trade", "is_terminal"]].reindex(index)
    panel = panel.rename(
        columns={"excess_return": "stock_excess", "is_terminal": "is_delisted"}
    ).reset_index()
    panel["market_excess"] = panel["date"].map(market_rows["excess_return"])
    panel["can_trade"] = (
        panel["can_trade"] & panel["date"].map(market_rows["can_trade"])
    ).fillna(False)
    panel["is_delisted"] = panel["is_delisted"].astype("boolean").fillna(False)
    return panel
