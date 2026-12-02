"""EW slope and support calculations shared by the two EW-based methods."""

from numbers import Integral, Real

import numpy as np

__all__ = ["ew_slope", "finite_number", "integer_count", "supported_ew_mass"]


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


def supported_ew_mass(weight_sum, half_life, minimum):
    # Each admitted pair adds one; every scheduled session decays old mass.
    # The benchmark is sum(q**j, j=0..minimum-1), q=2**(-1/half_life).
    # expm1 evaluates that geometric sum accurately when q is close to one.
    rate = -np.log(2.0) / half_life
    minimum_mass = np.expm1(minimum * rate) / np.expm1(rate)
    # Only boundary roundoff: preserve the exact consecutive-minimum onset.
    return weight_sum.ge(minimum_mass * (1 - 1e-12))
