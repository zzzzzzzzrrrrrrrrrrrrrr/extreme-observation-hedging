"""EW arithmetic shared by the two EW-based methods."""

from numbers import Integral, Real

import numpy as np

__all__ = ["ew_slope", "finite_number", "integer_count"]


def finite_number(value):
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_))
        and np.isfinite(value)
    )


def integer_count(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def ew_slope(market_ew, stock, shrinkage):
    variance = market_ew.var(bias=True)
    covariance = market_ew.cov(stock, bias=True)
    ols = covariance.div(variance.where(variance > 0))
    return (1 - shrinkage) * ols + shrinkage, variance, covariance
