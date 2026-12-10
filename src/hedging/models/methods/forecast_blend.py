"""Shrink an unclipped model forecast toward an aligned historical reference."""

import numpy as np

from hedging.models.api.forecasts import Forecasts


_KEYS = [
    "source_id",
    "clock_id",
    "series_id",
    "signal_session",
    "horizon",
    "target_session",
]


def blend_forecast_rows(primary, reference, *, weight=0.5, method_id):
    """Combine archived forecast deliveries without changing their sample or clock.

    A missing primary remains unavailable for the decision owner's EW fallback.
    A missing reference always prevents a new combined instruction. Clipping is
    deliberately left to the decision rule, after the raw forecasts are combined.
    """
    if not np.isfinite(weight) or not 0 <= weight <= 1 or not method_id:
        raise ValueError("Supply a model weight in [0, 1] and a method identity")
    keys = _KEYS + [k for k in ("family_id", "innovation_group_id") if k in primary]
    required = [*keys, "status", "beta_level"]
    for rows in (primary, reference):
        if not set(required).issubset(rows) or rows.duplicated(keys).any():
            raise ValueError("Forecasts need unique, complete source/time keys")
        if (
            rows[[key for key in keys if key != "target_session"]].isna().any().any()
            or (rows.target_session.isna() & ~rows.status.eq("outside_clock")).any()
        ) or not np.array_equal(
            np.isfinite(rows.beta_level.to_numpy(dtype=float)),
            rows.status.eq("available"),
        ):
            raise ValueError("Forecast status must agree with finite raw beta")
    joined = primary.merge(
        reference[required],
        on=keys,
        how="outer",
        suffixes=("", "_reference"),
        validate="one_to_one",
        indicator=True,
        sort=False,
    )
    if not joined._merge.eq("both").all():
        raise ValueError("Model and reference must retain identical scheduled keys")
    available = joined.status.eq("available") & joined.status_reference.eq("available")
    result = joined[primary.columns].copy()
    result["beta_level"] = np.where(
        available,
        weight * joined.beta_level + (1 - weight) * joined.beta_level_reference,
        np.nan,
    )
    result["status"] = np.where(
        ~joined.status_reference.eq("available"), "missing_reference", joined.status
    )
    result.loc[joined.target_session.isna(), "status"] = "outside_clock"
    result["method_id"] = method_id
    if "method" in result:
        result["method"] = method_id
    return result


def blend_forecasts(primary, reference, *, weight=0.5, method_id):
    """Return the existing Forecasts contract with the fitted model's provenance."""
    primary.verify()
    reference.verify()
    rows = blend_forecast_rows(
        primary.rows, reference.rows, weight=weight, method_id=method_id
    )
    return Forecasts(
        primary.signals,
        primary.experiment,
        method_id,
        rows,
        dict(
            primary.provenance,
            blend_weight=weight,
            blend_primary_id=primary.content_id,
            blend_reference_id=reference.content_id,
        ),
    )
