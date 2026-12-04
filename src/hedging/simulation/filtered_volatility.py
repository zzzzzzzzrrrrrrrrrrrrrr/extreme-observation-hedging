"""Predictable stock volatility for paired Student-t development simulations."""

from dataclasses import dataclass

import numpy as np

from .innovations import BackgroundPath, BackgroundSampler


@dataclass(frozen=True)
class StockFilter:
    """Normalized stock variance with lagged idiosyncratic and market feedback."""

    own: float
    carry: float
    market: float

    def __post_init__(self):
        p = np.asarray([self.own, self.carry, self.market])
        if not np.isfinite(p).all() or (p < 0).any() or p.sum() >= 1:
            raise ValueError(
                "Variance loadings must be nonnegative and sum to less than one"
            )

    @property
    def intercept(self):
        return 1 - self.own - self.carry - self.market

    def history(self, stock, market_scaled):
        """Predict each row from earlier closes, imputing missing squared shocks by variance."""
        u = np.asarray(stock, dtype=float)
        m = np.asarray(market_scaled, dtype=float)
        if u.ndim != 2 or m.shape != (len(u),) or not np.isfinite(m).all():
            raise ValueError("Provide stock columns on one complete market clock")
        h = np.ones_like(u)
        for t in range(1, len(u)):
            prev = np.where(np.isfinite(u[t - 1]), u[t - 1] ** 2, h[t - 1])
            h[t] = (
                self.intercept
                + self.own * prev
                + self.carry * h[t - 1]
                + self.market * m[t - 1] ** 2
            )
        return h

    def generate(self, z, market_scaled):
        h = 1.0
        out = np.empty(len(z))
        for t, (innov, market) in enumerate(zip(z, market_scaled, strict=True)):
            out[t] = np.sqrt(h) * innov
            h = (
                self.intercept
                + self.own * out[t] ** 2
                + self.carry * h
                + self.market * market**2
            )
        return out


def fit_stock_filter(u, market_scaled):
    """Choose normalized variance coefficients by training-only Student(5) quasi-likelihood."""
    best_loss = np.inf
    best = None
    for own in (0.04, 0.10, 0.18):
        for persistence in (0.85, 0.95, 0.985):
            for spill in (0.0, 0.025, 0.06):
                model = StockFilter(own, persistence - own - spill, spill)
                h = model.history(u, market_scaled)
                loss = np.nanmean(0.5 * np.log(h) + 3 * np.log1p(u**2 / (3 * h)))
                if loss < best_loss:
                    best_loss, best = loss, model
    if best is None:
        raise ValueError("No usable stock residuals")
    return best


@dataclass(frozen=True)
class FilteredBackground:
    """Add causal stock-scale feedback to an existing market/innovation sampler."""

    base: BackgroundSampler
    stock_filter: StockFilter

    def __call__(self, market_rng, stock_rng, size, market_sd):
        draw = self.base(market_rng, stock_rng, size, market_sd)
        stock = self.stock_filter.generate(
            draw.stock_innovations, draw.market / market_sd
        )
        return BackgroundPath(draw.market, stock, draw.market_variance)
