"""Causal daily excess-return implementations of the two robust beta benchmarks."""

import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def bswa_beta(x, y, *, min_pairs=60):
    """Welch (2022), Appendix A, evaluated at every close.

    Clamp stock excess returns to the ordered endpoints -2x and +4x.
    Fit an intercept with weights exp(-2 * market-session age / 256).
    The published executable appendix uses 256; the prose rounds to 252.
    Missing pairs are unobserved, while session age continues to advance.
    """
    valid = x.notna() & y.notna()
    x, y = x.where(valid), y.where(valid)
    bounded = y.clip(lower=np.minimum(-2 * x, 4 * x), upper=np.maximum(-2 * x, 4 * x))
    weighted = x.ewm(alpha=-np.expm1(-2 / 256), min_periods=min_pairs, adjust=True)
    variance = weighted.var(bias=True)
    return weighted.cov(bounded, bias=True).div(variance.where(variance > 0))


def rolling_ols_beta(x, y, *, window=252, min_pairs=60):
    """Ordinary intercept slope on admitted pairs in trailing market sessions."""
    valid = x.notna() & y.notna()
    x, y = x.where(valid), y.where(valid)
    roll = x.rolling(window, min_periods=min_pairs)
    variance = roll.var()
    return roll.cov(y).div(variance.where(variance > 0))


def _resistance_weight(u):
    # Smooth version of the rounded polynomial in Martin & Simin's appendix.
    # Written in the transition coordinate to preserve both endpoint weights.
    t = np.clip((np.minimum(np.abs(u), 2.7) ** 2 - 1.8**2) / (2.7**2 - 1.8**2), 0, 1)
    return (1 - t) ** 2 * (1 + 2 * t)


def _fit_window_batch(x, y, valid):
    """Solve independent intercept WLS equations with a fixed resistant scale."""
    width = x.shape[1]
    # Deterministic, disjoint time pairs distributed across the whole window.
    # Shift within jointly observed pairs for short warm-ups and irregular histories.
    order = np.argsort(~valid, axis=1, kind="stable")
    xs, ys = (np.take_along_axis(a, order, axis=1) for a in (x, y))
    count = valid.sum(axis=1)
    half = count // 2
    left = np.arange(width // 2)
    right = np.minimum(left + half[:, None], width - 1)
    dx = np.take_along_axis(xs, right, axis=1) - xs[:, : len(left)]
    dy = np.take_along_axis(ys, right, axis=1) - ys[:, : len(left)]
    pair_slopes = np.divide(
        dy, dx, out=np.full_like(dx, np.nan), where=(left < half[:, None]) & (dx != 0)
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        slope = np.nanmedian(pair_slopes, axis=1)
    # Parallel ties in a discrete market can leave this initialization undefined.
    # A horizontal start still allows the subsequent weighted fit to estimate beta.
    slope = np.nan_to_num(slope, nan=0.0)
    intercept = np.nanmedian(np.where(valid, y - slope[:, None] * x, np.nan), axis=1)
    err = y - intercept[:, None] - slope[:, None] * x
    mad = np.nanmedian(np.where(valid, np.abs(err), np.nan), axis=1)
    residual_floor = np.finfo(float).eps * 32 * np.maximum(1, np.max(np.abs(y), axis=1))
    scale = np.maximum(mad / 0.6744897501960817, residual_floor)
    # Rows which cannot solve the fixed-point equations do not issue a forecast.
    converged = np.zeros(len(x), dtype=bool)
    viable = np.ones(len(x), dtype=bool)
    for _ in range(60):
        active = np.flatnonzero(viable & ~converged)
        if not len(active):
            break
        xa, ya = x[active], y[active]
        res = ya - intercept[active, None] - slope[active, None] * xa
        w = _resistance_weight(res / scale[active, None]) * valid[active]
        mass = w.sum(axis=1)
        num = np.maximum(mass, 1e-100)
        xbar = (w * xa).sum(axis=1) / num
        ybar = (w * ya).sum(axis=1) / num
        centered_x = xa - xbar[:, None]
        var = (w * centered_x**2).sum(axis=1)
        highest = np.where(w > 0, xa, -np.inf).max(axis=1)
        lowest = np.where(w > 0, xa, np.inf).min(axis=1)
        good = (mass > 0) & (var > 0) & (highest > lowest)
        fit_b = np.divide(
            (w * centered_x * (ya - ybar[:, None])).sum(axis=1),
            var,
            out=np.full_like(var, np.nan),
            where=good,
        )
        fit_a = ybar - fit_b * xbar
        converged[active] = (
            good
            & (np.abs(fit_b - slope[active]) < 1e-7 * (1 + np.abs(fit_b)))
            & (np.abs(fit_a - intercept[active]) < 1e-7 * scale[active])
        )
        viable[active] = good
        intercept[active], slope[active] = fit_a, fit_b
    return np.where(converged, slope, np.nan)


def robust_wls_beta(x, y, *, window=252, min_pairs=60):
    """Rolling Martin–Simin (2003) redescending residual-weight/MAD implementation.

    One fit for every decision close, over the most recent `window` sessions.
    This implements their residual weight with a median-secant start and a fixed
    Gaussian-consistent MAD scale, explicitly replacing their S-PLUS initializer.
    A window with too little data, constant market, or a failed numerical fit
    gives missing beta. Ordinary observations are unit-weighted through 1.8 SD;
    the smooth weight reaches zero at 2.7 SD.
    """
    x = pd.Series(x, copy=False)
    y = pd.Series(y, index=x.index, copy=False)
    if not 3 <= min_pairs <= window:
        raise ValueError("Require 3 <= min_pairs <= window")
    xw, yw = (
        sliding_window_view(
            np.pad(s.to_numpy(float), (window - 1, 0), constant_values=np.nan), window
        )
        for s in (x, y)
    )
    valid = np.isfinite(xw) & np.isfinite(yw)
    eligible = np.flatnonzero(valid.sum(axis=1) >= min_pairs)
    out = np.full(len(x), np.nan)
    for start in range(0, len(eligible), 96):
        take = eligible[start : start + 96]
        ok = valid[take]
        out[take] = _fit_window_batch(
            np.where(ok, xw[take], 0), np.where(ok, yw[take], 0), ok
        )
    return pd.Series(out, index=x.index, name="robust_wls_beta")
