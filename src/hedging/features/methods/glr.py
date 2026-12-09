"""Causal Gaussian working-profile evidence from observable reference estimates."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from hedging.reference import ReferenceResult

__all__ = ["GLR_COLUMNS", "GLRSettings", "profile_gains", "build_glr_features"]

GLR_COLUMNS = ("glr_beta_gain", "glr_beta_margin")


@dataclass(frozen=True, kw_only=True)
class GLRSettings:
    """Observable reference rule and candidate suffix lengths for one window."""

    window: int
    minimum_post: int
    reference_rule: str = "frozen"

    def __post_init__(self):
        if (
            any(
                isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                for value in (self.window, self.minimum_post)
            )
            or not 1 <= self.minimum_post <= self.window
        ):
            raise ValueError("Require integer 1 <= minimum_post <= window")
        if self.reference_rule not in ("frozen", "updated"):
            raise ValueError(
                "Only observable frozen or updated references are accepted"
            )


def profile_gains(residual, design, minimum_post: int) -> np.ndarray:
    """Return nonnegative penalized B/O/V working gains, along the last axis.

    B fits one slope correction on each eligible suffix; V fits variance
    inflation on those suffixes. O fits one outlier or two adjacent outliers
    anywhere in the window. These are working Gaussian contrasts, not calibrated
    probabilities. Inputs are standardized observed residuals and market design.
    Missing windows must remain unavailable rather than being shortened.
    """
    r, a = np.asarray(residual, float), np.asarray(design, float)
    if r.shape != a.shape or r.ndim < 1 or min(r.shape) < 1:
        raise ValueError("Require aligned nonempty windows")
    if not np.isfinite(r).all() or not np.isfinite(a).all():
        raise ValueError("Require finite complete windows")
    window = r.shape[-1]
    GLRSettings(window=window, minimum_post=minimum_post)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        length = np.arange(minimum_post, window + 1)
        squares = r * r
        sse = np.cumsum(squares[..., ::-1], axis=-1)[..., minimum_post - 1 :]
        cross = np.cumsum((a * r)[..., ::-1], axis=-1)[..., minimum_post - 1 :]
        energy = np.cumsum((a * a)[..., ::-1], axis=-1)[..., minimum_post - 1 :]
        cross_squared, twice_energy = cross * cross, 2 * energy
        gain_b = np.divide(
            cross_squared, twice_energy, out=np.zeros_like(cross), where=energy > 0
        )
        if window == 1:
            # Avoid creating an artificial B-versus-O feature from roundoff.
            gain_b = np.where(a != 0, 0.5 * squares, 0.0)
        penalty = 0.5 * np.log(window) + np.log(window - minimum_post + 1)
        lb = np.maximum(0, gain_b.max(axis=-1) - penalty)
        multiplier = np.maximum(sse / length, 1)
        gain_v = np.where(
            sse > length, 0.5 * (sse - length - length * np.log(multiplier)), 0
        )
        lv = np.maximum(0, gain_v.max(axis=-1) - penalty)
        one = 0.5 * squares.max(axis=-1) - 0.5 * np.log(window)
        best_o = one
        if window >= 2:
            two = 0.5 * (squares[..., :-1] + squares[..., 1:]).max(axis=-1) - np.log(
                window
            )
            best_o = np.maximum(one, two)
        lo = np.maximum(0, best_o - np.log(2 * window - 1))
        out = np.stack((lb, lo, lv), axis=-1)
    if any(
        not np.isfinite(value).all()
        for value in (squares, sse, cross, energy, cross_squared, twice_energy, out)
    ):
        raise FloatingPointError("Working profile overflow")
    return out


def _one(rows, settings):
    values = {
        name: rows[name].to_numpy(dtype=float, na_value=np.nan)
        for name in (
            "market_excess",
            "stock_excess",
            "alpha_before",
            "beta_before",
            "scale_before",
        )
    }
    if any(np.isinf(value).any() for value in values.values()):
        raise FloatingPointError("Infinite observable GLR input")
    selected = rows["residual_selected"]
    if selected.isna().any() or not pd.api.types.is_bool_dtype(selected):
        raise ValueError("Require an explicit boolean residual selection")
    out = np.full((len(rows), len(GLR_COLUMNS)), np.nan)
    for end in range(settings.window - 1, len(rows)):
        start = end - settings.window + 1
        window = slice(start, end + 1)
        scale = values["scale_before"][start]
        if not np.isfinite(scale) or scale <= 0 or not selected.iloc[window].all():
            continue
        x, y = values["market_excess"][window], values["stock_excess"][window]
        reference_index = start if settings.reference_rule == "frozen" else window
        alpha = values["alpha_before"][reference_index]
        beta = values["beta_before"][reference_index]
        if not all(np.isfinite(value).all() for value in (x, y, alpha, beta)):
            continue
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            residual, design = (y - alpha - beta * x) / scale, x / scale
        if not np.isfinite(residual).all() or not np.isfinite(design).all():
            raise FloatingPointError("GLR standardization overflow")
        gains = profile_gains(residual, design, settings.minimum_post)
        out[end] = (gains[0], gains[0] - max(gains[1:]))
    result = rows[["series_id", "session"]].reset_index(drop=True).copy()
    result[list(GLR_COLUMNS)] = out
    return result


def build_glr_features(
    reference: ReferenceResult, settings: GLRSettings
) -> pd.DataFrame:
    """Produce two optional observables on the complete reference session grid.

    Both rules use the residual scale immediately before the window. Frozen
    coefficients are also from that close; updated coefficients use each day's
    own prior estimates. All returns must be admitted by residual_selection.
    Incomplete windows or unavailable estimates remain NaN; zero design energy
    gives zero B gain. No onset, simulated truth or oracle reference is accepted.
    Callers select windows and compose these columns with other feature producers.
    """
    history = reference.source_history
    clock = history.calendar
    sessions = clock.sessions[
        clock.position(reference.start) : clock.position(reference.end) + 1
    ]
    columns = [
        "series_id",
        "session",
        "market_excess",
        "stock_excess",
        "alpha_before",
        "beta_before",
        "scale_before",
        "residual_selected",
    ]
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
