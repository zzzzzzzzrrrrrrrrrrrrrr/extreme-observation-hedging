"""Innovation draws composed with a compatible location/scale generating law."""

from collections.abc import Callable

import numpy as np

__all__ = ["InnovationSampler", "standard_normal"]

InnovationSampler = Callable[[np.random.Generator, int], np.ndarray]


def standard_normal(rng: np.random.Generator, size: int) -> np.ndarray:
    """Draw iid centered, unit-variance Gaussian innovations from the given stream."""
    return rng.standard_normal(size)
