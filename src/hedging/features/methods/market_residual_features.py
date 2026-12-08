"""Causal bounded evidence, residual reversal and residual-energy change."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from hedging.reference import ReferenceResult

__all__ = ["EVIDENCE_COLUMNS", "EvidenceSettings", "build_evidence_features"]

EVIDENCE_COLUMNS = (
    "bounded_market_residual_score",
    "local_residual_reversal",
    "residual_energy_switch",
)


@dataclass(frozen=True, kw_only=True)
class EvidenceSettings:
    """Session windows and cap for this method, independent of predictor selection."""

    bounded_window: int
    contribution_cap: float
    market_lookback: int
    market_min_periods: int
    recent_energy_window: int
    previous_energy_window: int

    def __post_init__(self):
        for name in (
            "bounded_window",
            "market_lookback",
            "market_min_periods",
            "recent_energy_window",
            "previous_energy_window",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer session count")
        if not 2 <= self.market_min_periods <= self.market_lookback:
            raise ValueError("Require 2 <= market_min_periods <= market_lookback")
        cap = self.contribution_cap
        if (
            isinstance(cap, bool)
            or not isinstance(cap, Real)
            or not np.isfinite(cap)
            or cap <= 0
        ):
            raise ValueError("contribution_cap must be finite and positive")


def _no_infinity(*values):
    if any(np.isinf(np.asarray(value, dtype=float)).any() for value in values):
        raise FloatingPointError("Infinite input or overflow in observable evidence")


def _rolling(values, window, operation, *, minimum=None):
    required = window if minimum is None else minimum
    rolling = values.rolling(window, min_periods=required)
    result = getattr(rolling, operation)()
    ready = values.notna().rolling(window, min_periods=1).sum().ge(required)
    if (ready & ~np.isfinite(result)).any():
        raise FloatingPointError("Nonfinite aggregate on a ready evidence window")
    return result


def _one(rows, settings):
    x, e, scale = (
        pd.Series(rows[name].to_numpy(dtype=float, na_value=np.nan))
        for name in ("market_excess", "residual", "scale_before")
    )
    _no_infinity(x, e, scale)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = e.div(scale.where(scale > 0))
        market_sd = _rolling(
            x.shift(),
            settings.market_lookback,
            "std",
            minimum=settings.market_min_periods,
        )
        q = x.div(market_sd.where(market_sd > 0))
        product, energy = q * z, q * q
        reversal, squares = -z * z.shift(), e * e
        _no_infinity(z, market_sd, q, product, energy, reversal, squares)
        numerator = _rolling(
            product.clip(-settings.contribution_cap, settings.contribution_cap),
            settings.bounded_window,
            "sum",
        )
        denominator = _rolling(energy, settings.bounded_window, "sum")
        recent = _rolling(squares, settings.recent_energy_window, "mean")
        previous = _rolling(squares, settings.previous_energy_window, "mean").shift(
            settings.recent_energy_window
        )
        total = recent + previous
        _no_infinity(numerator, denominator, recent, previous, total)
        bounded = numerator.div(denominator.where(denominator > 0).pow(0.5))
        switch = (recent - previous).div(total.where(total > 0))
        switch = switch.mask(recent.eq(0) & previous.eq(0), 0.0)
        _no_infinity(bounded, switch)
    result = rows[["series_id", "session"]].reset_index(drop=True).copy()
    for name, values in zip(EVIDENCE_COLUMNS, (bounded, reversal, switch), strict=True):
        result[name] = values.to_numpy()
    return result


def build_evidence_features(
    reference: ReferenceResult, settings: EvidenceSettings
) -> pd.DataFrame:
    """Return three optional observables on every declared series/session key.

    Bounded evidence sums clipped q*z contributions and divides by sqrt(sum q²),
    where z uses each date's prior residual scale and q uses the prior market
    sample SD (ddof=1). Reversal is -z[t]*z[t-1]. The energy contrast compares
    recent mean residual² with the preceding disjoint window. It is uncentered
    energy, not a variance estimate or a known mechanism label.

    Current-close observations are allowed; no future value or true state is
    used. Required residual windows are complete, without dropping missing
    sessions. Market SD separately allows its configured minimum valid count.
    Nonpositive/missing scales leave standardized features unavailable; they
    do not affect raw-energy availability. Both-zero energies give zero; zero
    bounded denominator remains missing. Arithmetic overflow fails explicitly.

    Compose this table with other producers by exact one-to-one keys and declare
    a new ordered feature schema/version. Unselected columns need not be inputs.
    """
    history = reference.source_history
    clock = history.calendar
    sessions = clock.sessions[
        clock.position(reference.start) : clock.position(reference.end) + 1
    ]
    columns = ["series_id", "session", "market_excess", "residual", "scale_before"]
    rows = reference.rows.loc[:, columns].copy()
    rows.attrs.clear()
    groups = rows.groupby("series_id", sort=False, dropna=False)
    if set(groups.indices) != set(history.series_ids):
        raise ValueError("Reference rows must cover the expected series")
    frames = []
    for series_id in history.series_ids:
        group = groups.get_group(series_id).sort_values("session")
        if not pd.Index(group["session"]).equals(sessions):
            raise ValueError(
                "Reference rows must cover each expected session exactly once"
            )
        frames.append(_one(group, settings))
    return pd.concat(frames, ignore_index=True)
