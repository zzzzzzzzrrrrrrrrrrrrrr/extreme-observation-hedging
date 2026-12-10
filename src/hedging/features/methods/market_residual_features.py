"""Causal bounded evidence, residual reversal and residual-energy change."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from hedging.reference import ReferenceResult
from hedging.domain import TradingCalendar
from hedging.features import FEATURE_COLUMNS

__all__ = [
    "EVIDENCE_COLUMNS",
    "EvidenceSettings",
    "build_evidence_features",
    "build_evidence_features_dense",
    "AlignmentSettings",
    "alignment_feature_columns",
    "build_alignment_features",
    "alignment_features_dense",
]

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


def build_evidence_features_dense(
    reference: Mapping[str, np.ndarray], settings: EvidenceSettings
) -> np.ndarray:
    """Apply the keyed evidence arithmetic to complete dense session grids.

    Inputs have shape [family, stock, session]. NaN denotes an unavailable
    observation, never a removed date. Output adds EVIDENCE_COLUMNS as its last
    axis. The caller supplies already causal reference arrays on the same clock.
    """
    names = ("market_excess", "residual", "scale_before")
    values = {name: np.asarray(reference[name], dtype=float) for name in names}
    shape = values[names[0]].shape
    if (
        len(shape) != 3
        or min(shape) == 0
        or any(value.shape != shape for value in values.values())
    ):
        raise ValueError("Require matching nonempty family/stock/session arrays")
    flattened = {name: value.reshape(-1, shape[-1]) for name, value in values.items()}
    result = []
    for position in range(shape[0] * shape[1]):
        rows = pd.DataFrame(
            {name: value[position] for name, value in flattened.items()}
        ).assign(series_id=position, session=np.arange(shape[-1]))
        result.append(_one(rows, settings)[list(EVIDENCE_COLUMNS)].to_numpy(float))
    return np.asarray(result).reshape(*shape, len(EVIDENCE_COLUMNS))


@dataclass(frozen=True, kw_only=True)
class AlignmentSettings:
    """Trailing session windows and componentwise clipping, shared by all subsets."""

    windows: tuple[int, ...]
    clip: float

    def __post_init__(self):
        windows = tuple(self.windows)
        if (
            not windows
            or len(set(windows)) != len(windows)
            or any(
                isinstance(w, (bool, np.bool_)) or not isinstance(w, Integral) or w < 2
                for w in windows
            )
        ):
            raise ValueError("Require distinct integer session windows >= 2")
        if (
            isinstance(self.clip, (bool, np.bool_))
            or not isinstance(self.clip, Real)
            or not np.isfinite(self.clip)
            or self.clip <= 0
        ):
            raise ValueError("clip must be finite and positive")
        object.__setattr__(self, "windows", windows)


def alignment_feature_columns(settings: AlignmentSettings) -> tuple[str, ...]:
    """Names of optional observables, independent of any baseline/subset choice."""
    return (
        "standardized_market_return",
        *(
            f"{name}_{window}"
            for window in settings.windows
            for name in (
                "market_residual_alignment",
                "clipped_alignment",
                "residual_energy",
                "residual_concentration",
                "market_energy",
            )
        ),
    )


def _alignment_columns(settings, feature_columns):
    available = alignment_feature_columns(settings)
    if feature_columns is None:
        return available
    if isinstance(feature_columns, (str, set, frozenset, dict)):
        raise ValueError("Select an ordered subset of alignment feature names")
    names = tuple(feature_columns)
    if not names or len(set(names)) != len(names) or not set(names) <= set(available):
        raise ValueError("Select distinct names from alignment_feature_columns")
    return names


def alignment_features_dense(
    base: np.ndarray,
    settings: AlignmentSettings,
    *,
    feature_columns: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Produce optional evidence from [..., session, FEATURE_COLUMNS] observables.

    The session axis must be a complete ordered clock, including NaN observations.
    z is standardized_residual and q is market_excess / market_volatility, where
    the latter is the caller's causal prior market SD. Alignment is sum(q*z) /
    sqrt(sum(q²)); clipped alignment replaces each q and z by clip(q) and clip(z)
    in both numerator and denominator. This differs from clipping the product.
    Energy means z² or q²; concentration is max(z²)/sum(z²), zero if all z=0.
    Every dependent window must be complete. Zero market energy is unavailable.
    Only the selected new columns are returned, in their declared order.
    """
    names = _alignment_columns(settings, feature_columns)
    base = np.asarray(base, dtype=float)
    if (
        base.ndim < 2
        or base.shape[-1] != len(FEATURE_COLUMNS)
        or min(base.shape) == 0
        or np.isinf(base).any()
    ):
        raise ValueError("Require nonempty finite-or-missing baseline feature arrays")
    sessions = base.shape[-2]

    def wide(name):
        return pd.DataFrame(
            base[..., FEATURE_COLUMNS.index(name)].reshape(-1, sessions).T
        )

    z, scale = wide("standardized_residual"), wide("market_volatility")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q = wide("market_excess").div(scale.where(scale > 0))
        qc, zc = (
            q.clip(-settings.clip, settings.clip),
            z.clip(-settings.clip, settings.clip),
        )
        q2, z2, qc2, product, clipped = q * q, z * z, qc * qc, q * z, qc * zc
        _no_infinity(q, q2, z2, qc2, product, clipped)
        outputs = {"standardized_market_return": q}

        def aggregate(values, window, operation):
            result = getattr(values.rolling(window, min_periods=window), operation)()
            ready = values.notna().rolling(window, min_periods=1).sum().eq(window)
            if (ready & ~np.isfinite(result)).to_numpy().any():
                raise FloatingPointError(
                    "Nonfinite aggregate on a ready alignment window"
                )
            return result

        for window in settings.windows:
            market = aggregate(q2, window, "sum")
            bounded_market = aggregate(qc2, window, "sum")
            residual = aggregate(z2, window, "sum")
            outputs[f"market_residual_alignment_{window}"] = aggregate(
                product, window, "sum"
            ).div(market.where(market > 0).pow(0.5))
            outputs[f"clipped_alignment_{window}"] = aggregate(
                clipped, window, "sum"
            ).div(bounded_market.where(bounded_market > 0).pow(0.5))
            outputs[f"residual_energy_{window}"] = residual / window
            concentration = aggregate(z2, window, "max").div(
                residual.where(residual > 0)
            )
            outputs[f"residual_concentration_{window}"] = concentration.mask(
                residual.eq(0), 0.0
            )
            outputs[f"market_energy_{window}"] = market / window
        _no_infinity(*outputs.values())
    return np.stack(
        [outputs[name].to_numpy().T.reshape(base.shape[:-1]) for name in names], axis=-1
    )


def build_alignment_features(
    base: pd.DataFrame,
    calendar: TradingCalendar,
    settings: AlignmentSettings,
    *,
    feature_columns: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Return keyed optional evidence; callers compose baseline and selected extras.

    Accept exactly the baseline observables and keys, with every calendar session
    explicit between each series' first and last row. Metadata/truth is excluded.
    """
    names = _alignment_columns(settings, feature_columns)
    keys = ["series_id", "session"]
    if (
        base.empty
        or not base.columns.is_unique
        or set(base) != {*keys, *FEATURE_COLUMNS}
        or base[keys].isna().any().any()
        or base.duplicated(keys).any()
    ):
        raise ValueError(
            "Require unique stock/session keys and exactly baseline observables"
        )
    frames = []
    for _, group in base.groupby("series_id", sort=False):
        group = group.sort_values("session").reset_index(drop=True)
        labels = pd.Index([calendar.label(value) for value in group.session])
        first, last = calendar.position(labels[0]), calendar.position(labels[-1])
        if not labels.equals(calendar.sessions[first : last + 1]):
            raise ValueError(
                "Every market session must be explicit, including missing inputs"
            )
        values = alignment_features_dense(
            group[list(FEATURE_COLUMNS)].to_numpy(dtype=float, na_value=np.nan),
            settings,
            feature_columns=names,
        )
        result = group[keys].copy()
        result.attrs.clear()
        result[list(names)] = values
        frames.append(result)
    return pd.concat(frames, ignore_index=True)
