"""Innovation draws composed with a compatible location/scale generating law."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = [
    "InnovationSampler",
    "BackgroundPath",
    "BackgroundSampler",
    "standard_normal",
]

InnovationSampler = Callable[[np.random.Generator, int], np.ndarray]


@dataclass(frozen=True)
class BackgroundPath:
    """Shared market excess returns, unit-scale stock shocks and predictable variance."""

    market: np.ndarray
    stock_innovations: np.ndarray
    market_variance: np.ndarray


BackgroundSampler = Callable[
    [np.random.Generator, np.random.Generator, int, float], BackgroundPath
]


def standard_normal(rng: np.random.Generator, size: int) -> np.ndarray:
    """Draw iid centered, unit-variance Gaussian innovations from the given stream."""
    return rng.standard_normal(size)
