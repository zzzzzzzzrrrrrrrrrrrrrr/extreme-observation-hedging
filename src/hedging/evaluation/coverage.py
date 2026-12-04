"""Independently scheduled observation keys and delivery reconciliation."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

__all__ = ["expected_sessions", "reconcile"]

DAY_KEY = ["series_id", "session"]
EVENT_KEY = ["series_id", "signal_session", "scoring_horizon"]
_SCOPE = (
    "clock_id",
    "source_id",
    "market_source_id",
    "dgp_id",
    "dgp_version",
    "feature_spec_id",
    "plan_id",
)


def _keys(frame, keys, name):
    if not frame.columns.is_unique or not set(keys).issubset(frame.columns):
        raise ValueError(f"{name} lacks unique columns for {keys}")
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{name} has missing or duplicate identity in {keys}")


def expected_sessions(calendar, series_ids, *, first, last):
    """Schedule all requested stock/date records, including suspensions and exits.

    Use an independently specified subset of this grid for a shorter path life.
    Its sessions can be nonconsecutive Gregorian dates on the supplied market clock.
    """
    start, end = calendar.position(first), calendar.position(last)
    ids = pd.Index(series_ids)
    if start > end or ids.empty or ids.hasnans or not ids.is_unique:
        raise ValueError(
            "Supply an ordered interval and distinct nonmissing series IDs"
        )
    sessions = calendar.sessions[start : end + 1]
    grid = pd.MultiIndex.from_product([ids, sessions], names=DAY_KEY).to_frame(
        index=False
    )
    return grid.assign(clock_id=calendar.clock_id)


def _scope_frame(frame):
    # A single batch may stamp metadata once. Row stamps survive concatenation
    # across distinct, explicitly identified generations and clock versions.
    stamps = {k: frame.attrs[k] for k in _SCOPE if k in frame.attrs}
    if "generation_id" in frame.attrs:
        generation = frame.attrs["generation_id"]
        if "source_id" in stamps and generation != stamps["source_id"]:
            raise ValueError("Conflicting source_id and generation_id metadata")
        stamps["source_id"] = generation
    added = {}
    for key, stamp in stamps.items():
        if key in frame:
            if not frame[key].eq(stamp).fillna(False).all():
                raise ValueError(f"Conflicting {key} between row and batch metadata")
        else:
            added[key] = stamp
    return frame.assign(**added) if added else frame


def _identity(expected, frame, keys, *, require_clock=False):
    if frame.empty:
        return
    expected = _scope_frame(expected)
    frame = _scope_frame(frame)
    if ("dgp_id" in expected) != ("dgp_version" in expected):
        raise ValueError("The expected DGP needs both dgp_id and dgp_version")
    shared = []
    for col in _SCOPE:
        if col not in expected or col in keys:
            continue
        if expected[col].isna().any():
            raise ValueError(f"The expected grid has a missing {col}")
        if col in frame:
            shared.append(col)
        elif require_clock or col != "clock_id":
            raise ValueError(f"The delivery is missing its declared {col}")
    if not shared:
        return
    matched = frame[keys + shared].merge(
        expected[keys + shared],
        on=keys,
        suffixes=("", "_expected"),
        validate="one_to_one",
    )
    for col in shared:
        if not matched[col].eq(matched[col + "_expected"]).fillna(False).all():
            raise ValueError(f"Conflicting {col} on a scheduled key")


def reconcile(expected, results, *, keys, allowed_exclusions):
    """Return a long audit for explicitly named methods on independent keys.

    Documented exclusions must be enumerated by the frozen protocol. A missing
    result row is an omitted calculation, even when every method missed it.
    Duplicate and out-of-universe records are invalid deliveries.
    """
    keys = list(keys)
    expected = _scope_frame(expected)
    _keys(expected, keys, "Expected observations")
    if isinstance(allowed_exclusions, str):
        raise ValueError("Enumerate allowed status names as a collection")
    allowed = set(allowed_exclusions)
    if "available" in allowed or any(
        not isinstance(s, str) or not s.strip() for s in allowed
    ):
        raise ValueError("Excluded status names must be explicit nonempty reasons")
    if not isinstance(results, Mapping) or not results:
        raise ValueError("Supply the frozen set of methods and their result tables")
    names = [*keys, *[k for k in _SCOPE if k in expected and k not in keys]]
    grid = expected[names]
    expected_keys = pd.MultiIndex.from_frame(grid[keys])
    audits = []
    for method, frame in results.items():
        if not isinstance(method, str) or not method.strip():
            raise ValueError("Each method needs a nonempty name")
        _keys(frame, keys, method)
        if "status" not in frame:
            raise ValueError(f"{method} needs a status on every delivered row")
        delivery = frame[keys + ["status"]].astype({"status": object})
        if not delivery.status.map(
            lambda value: isinstance(value, str) and bool(value.strip())
        ).all():
            raise ValueError(f"{method} needs a status on every delivered row")
        if not pd.MultiIndex.from_frame(frame[keys]).isin(expected_keys).all():
            raise ValueError(f"{method} delivered unexpected keys outside the protocol")
        _identity(expected, frame, keys, require_clock=True)
        audit = grid.merge(
            delivery,
            on=keys,
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        audit["method"] = method
        audit["coverage"] = np.select(
            [
                audit["_merge"].eq("left_only"),
                audit.status.eq("available"),
                audit.status.isin(allowed),
            ],
            ["omitted", "available", "excluded"],
            default="unexpected_missing",
        )
        audits.append(audit.drop(columns="_merge"))
    return pd.concat(audits, ignore_index=True)


def _paired(coverage, keys):
    bad = coverage.coverage.isin(["omitted", "unexpected_missing"])
    if bad.any():
        row = coverage.loc[bad].iloc[0]
        raise ValueError(
            f"{row.coverage} for {row.method} at {tuple(row[k] for k in keys)}, status={row.status!r}. "
            "Inspect reconcile() before scoring."
        )
    common = (
        coverage.assign(ready=coverage.coverage.eq("available"))
        .groupby(keys, as_index=False, sort=False, observed=True)
        .ready.all()
    )
    return common.loc[common.ready, keys]


def _numbers(frame, fields, *, allow_missing):
    for col in fields:
        if (
            col not in frame
            or pd.api.types.is_bool_dtype(frame[col])
            or frame[col].dtype.kind in "mM"
        ):
            raise ValueError(f"Expected numeric {col}")
        numeric = pd.to_numeric(frame[col], errors="raise")
        if pd.api.types.is_complex_dtype(numeric):
            raise ValueError(f"Expected real numeric {col}")
        values = numeric.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any() or (not allow_missing and np.isnan(values).any()):
            raise ValueError(f"Invalid or unavailable {col}")
        frame[col] = values
    return frame
