"""Interpret CRSP CIZ daily flags on an independently supplied session calendar."""

from datetime import date
from decimal import Decimal
from numbers import Real

import numpy as np
import pandas as pd

__all__ = ["ciz_return_status"]


SINGLE_SESSION_RETURN_FLAGS = frozenset({"D1", "D2", "D3", "D4", "DU"})


def ciz_numeric(values: pd.Series, name: str) -> pd.Series:
    """Read real-valued CIZ or factor fields, allowing numeric text and missing data."""
    kind = values.dtype.kind
    if kind not in "iuf":
        types = values.dropna().map(type).unique()
        if kind in "bcmM" or any(
            not issubclass(t, (Real, Decimal, str))
            or issubclass(t, (bool, np.bool_, np.timedelta64))
            for t in types
        ):
            raise ValueError(f"{name} requires real numeric values or missing data.")
    return pd.to_numeric(values, errors="raise")


def ciz_dates(values, *, allow_missing=False):
    """Read date labels without silently discarding times or time zones."""
    labels = pd.Index(values)
    if not isinstance(labels, pd.DatetimeIndex) and not all(
        isinstance(value, (date, str, np.datetime64))
        for value in labels.dropna().unique()
    ):
        raise ValueError("CIZ session dates must be plain calendar dates.")
    dates = pd.DatetimeIndex(pd.to_datetime(labels, errors="raise", format="ISO8601"))
    if (
        dates.tz is not None
        or (not allow_missing and dates.hasnans)
        or not dates.equals(dates.normalize())
    ):
        raise ValueError("CIZ session dates must be plain calendar dates.")
    return dates


def ciz_return_status(rows: pd.DataFrame, previous: pd.Series) -> pd.Series:
    """Classify each leg's simple total return, including on delisting rows.

    `previous` maps session dates to their preceding market close. A known
    mismatch or P-series duration is a non-session interval. An unknown start
    or other duration (including DD) does not verify a single-session payoff.
    Reported missing returns and flags are distinct from invalid numeric values
    and incomplete return flags. The exit flag has its own availability. The
    same return test applies to stocks and SPY.
    """
    dates = pd.Series(ciz_dates(rows["dlycaldt"]), index=rows.index)
    expected = dates.map(previous)
    start = pd.Series(
        ciz_dates(rows["dlyprevdt"], allow_missing=True), index=rows.index
    )
    duration = rows["dlyretdurflg"].astype("string")
    one_session = duration.isin(SINGLE_SESSION_RETURN_FLAGS) & start.eq(expected)
    wrong_start = start.notna() & expected.notna() & start.ne(expected)

    returns = ciz_numeric(rows["dlyret"], "dlyret")
    missing_flag = rows["dlyretmissflg"].astype("string")
    invalid = ~np.isfinite(returns) | returns.lt(-1) | missing_flag.isna()
    status = pd.Series(
        pd.Categorical.from_codes(
            np.zeros(len(rows), dtype=np.int8),
            categories=[
                "observed",
                "missing",
                "invalid",
                "non_session",
                "unverified_interval",
            ],
        ),
        index=rows.index,
    )
    status.loc[~one_session] = "unverified_interval"
    status.loc[wrong_start | duration.str.startswith("P", na=False)] = "non_session"
    status.loc[missing_flag.ne("NA").fillna(False)] = "missing"
    status.loc[invalid.fillna(False)] = "invalid"
    status.loc[returns.isna()] = "missing"
    return status


def ciz_can_trade(rows: pd.DataFrame, *, legacy_cache=False) -> pd.Series:
    """Return three-valued evidence for the pilot's close trading screen."""
    volume = ciz_numeric(rows["dlyvol"], "dlyvol").astype("Float64")
    volume = volume.where(np.isfinite(volume) & volume.ge(0))
    can_trade = (
        rows["dlydelflg"].map({"Y": False, "N": True}).astype("boolean")
        & rows["tradingstatusflg"].astype("string").eq("A")
        & volume.gt(0)
    )
    if not legacy_cache:
        can_trade &= rows["dlyprcflg"].astype("string").eq("TR") & rows[
            "conditionaltype"
        ].astype("string").eq("RW")
    return can_trade.astype("boolean")
