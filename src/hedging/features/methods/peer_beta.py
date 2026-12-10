"""Causal partial pooling of fast-minus-slow beta changes in a fixed peer group.

These are observable statistics, not state labels or future beta forecasts.
Working standard errors assume independent, homoskedastic errors over time and
treat estimated covariance and between-stock variance as fixed. They are inputs
to empirical calibration, not confidence intervals with guaranteed coverage.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

__all__ = ["PeerBetaSettings", "build_peer_beta_features"]

_COLUMNS = (
    "own_beta_change",
    "own_beta_change_se",
    "pooled_beta_change",
    "pooled_beta_change_se",
    "own_minus_peer_change",
    "group_beta_change",
    "between_variance",
)


@dataclass(frozen=True, kw_only=True)
class PeerBetaSettings:
    """Explicit calendar windows, common support and covariance regularization."""

    fast_window: int
    slow_window: int
    min_slow: int
    covariance_shrinkage: float
    variance_floor: float

    def __post_init__(self):
        for name, minimum in (("fast_window", 2), ("slow_window", 3), ("min_slow", 3)):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.min_slow > self.slow_window:
            raise ValueError("min_slow cannot exceed slow_window")
        for name in ("covariance_shrinkage", "variance_floor"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite real number")
        if not 0 <= self.covariance_shrinkage <= 1:
            raise ValueError("covariance_shrinkage must be between zero and one")
        if self.variance_floor <= 0:
            raise ValueError("variance_floor must be strictly positive")


def _regression(x, y, mask):
    """OLS with an intercept on the same retained dates for all group members."""
    n = mask.sum(axis=-1)
    xc = np.where(mask, x - (x * mask).sum(axis=-1)[:, None] / n[:, None], 0.0)
    retained = np.where(mask[:, None, :], y, 0.0)
    mean_y = retained.sum(axis=-1) / n[:, None]
    yc = np.where(mask[:, None, :], y - mean_y[:, :, None], 0.0)
    sxx = np.square(xc).sum(axis=-1)
    # An exactly constant market is unavailable even when mean rounding leaves
    # tiny nonzero centered values.
    spread = np.max(np.where(mask, x, -np.inf), axis=-1) - np.min(
        np.where(mask, x, np.inf), axis=-1
    )
    valid = (sxx > 0) & (spread > 0) & np.isfinite(sxx)
    slopes = np.divide(
        np.einsum("ft,fmt->fm", xc, yc),
        sxx[:, None],
        out=np.full(y.shape[:2], np.nan),
        where=valid[:, None],
    )
    residual = yc - slopes[:, :, None] * xc[:, None, :]
    return slopes, residual, sxx, valid


def _pool(change, covariance):
    """Empirical-Bayes normal random effects with a flat common-mean prior."""
    members = change.shape[1]
    eye = np.eye(members)
    centered = change - change.mean(axis=1, keepdims=True)
    # tr(P C), P = I - 11'/m, removes uncertainty in the common group mean.
    noise_dispersion = (
        np.trace(covariance, axis1=1, axis2=2) - covariance.sum(axis=(1, 2)) / members
    )
    tau = np.maximum(
        0.0, (np.square(centered).sum(axis=1) - noise_dispersion) / (members - 1)
    )
    inverse = np.linalg.inv(covariance + tau[:, None, None] * eye)
    precision = inverse.sum(axis=(1, 2))
    weights = inverse.sum(axis=1) / precision[:, None]
    mean = np.einsum("fm,fm->f", weights, change)
    adjustment = tau[:, None, None] * inverse
    pooled = mean[:, None] + np.einsum("fij,fj->fi", adjustment, change - mean[:, None])
    q = 1.0 - adjustment.sum(axis=-1)
    # C A is algebraically tau*I - tau**2*inverse, without subtracting two
    # nearly equal large matrices when between-stock dispersion is large.
    focus_variance = np.einsum("fi,fi->f", covariance[:, 0, :], adjustment[:, :, 0])
    focus_variance += np.square(q[:, 0]) / precision
    return pooled[:, 0], np.sqrt(np.maximum(0.0, focus_variance)), mean, tau


def build_peer_beta_features(
    market: np.ndarray, stock: np.ndarray, settings: PeerBetaSettings
) -> dict[str, np.ndarray]:
    """Return causal group statistics on the complete input session grid.

    market has shape [family, session], stock [family, member, session], and
    member zero is the focus. Stock NaNs denote missing observations. Infinity,
    missing market returns and misaligned arrays are rejected. Every output has
    shape [family, session]; unavailable results remain NaN.

    At t, estimate each member's slope with an intercept on the trailing fast
    window ending at t and the immediately preceding slow window. All fast
    dates must be observed for every member; slow regressions use only dates
    observed jointly for the entire group, with at least min_slow such dates.
    Windows count calendar positions, never the last available observations.
    Both full calendar windows must exist before any statistic is published.

    The slow regression's residual covariance (n-2 denominator), shrunk toward
    its diagonal plus variance_floor*I, determines the working covariance of
    the slope difference. A nonnegative method-of-moments between-stock
    variance allows heterogeneous changes; zero implies complete pooling of
    changes, not equality of the stocks' beta levels. No intervention time,
    true beta, label or future observation is an argument.
    """
    x, y = np.asarray(market, dtype=float), np.asarray(stock, dtype=float)
    if (
        x.ndim != 2
        or y.ndim != 3
        or min(x.shape) == 0
        or y.shape[0] != x.shape[0]
        or y.shape[2] != x.shape[1]
        or y.shape[1] < 2
        or not np.isfinite(x).all()
        or np.isinf(y).any()
    ):
        raise ValueError(
            "Require aligned finite market and at least two stock members; stock NaNs are allowed"
        )
    output = {name: np.full(x.shape, np.nan) for name in _COLUMNS}
    fast, slow = settings.fast_window, settings.slow_window
    eye = np.eye(y.shape[1])
    for t in range(fast + slow - 1, x.shape[1]):
        first = t + 1 - fast
        xs, ys = x[:, first - slow : first], y[:, :, first - slow : first]
        xf, yf = x[:, first : t + 1], y[:, :, first : t + 1]
        slow_mask = np.isfinite(ys).all(axis=1)
        selected = np.flatnonzero(
            (slow_mask.sum(axis=1) >= settings.min_slow)
            & np.isfinite(yf).all(axis=(1, 2))
        )
        if not len(selected):
            continue
        mask = slow_mask[selected]
        bs, residual, ss, slow_ok = _regression(xs[selected], ys[selected], mask)
        bf, _, sf, fast_ok = _regression(
            xf[selected], yf[selected], np.ones((len(selected), fast), dtype=bool)
        )
        available = slow_ok & fast_ok
        selected = selected[available]
        if not len(selected):
            continue
        residual = residual[available]
        covariance = (
            np.einsum("fmt,fnt->fmn", residual, residual)
            / (mask[available].sum(axis=1) - 2)[:, None, None]
        )
        diagonal = covariance * eye
        covariance = (
            (1 - settings.covariance_shrinkage) * covariance
            + settings.covariance_shrinkage * diagonal
            + settings.variance_floor * eye
        )
        covariance *= (1 / sf[available] + 1 / ss[available])[:, None, None]
        change = bf[available] - bs[available]
        pooled, standard_error, mean, tau = _pool(change, covariance)
        values = (
            change[:, 0],
            np.sqrt(covariance[:, 0, 0]),
            pooled,
            standard_error,
            change[:, 0] - change[:, 1:].mean(axis=1),
            mean,
            tau,
        )
        for name, value in zip(_COLUMNS, values, strict=True):
            output[name][selected, t] = value
    return output
