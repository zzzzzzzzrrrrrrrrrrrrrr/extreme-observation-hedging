"""Named generating mechanisms shared by simulation, supervision and model records."""

from collections.abc import Mapping
from numbers import Real

# Generation visits these labels in this order when accumulating its artifact digest.
MECHANISMS = ("N", "O", "V", "B")

__all__ = ["MECHANISMS", "mechanism_prior"]


def mechanism_prior(mapping: Mapping[str, float]) -> dict[str, float]:
    """Validate a named prior and return its masses in canonical state order."""
    import numpy as np

    if not isinstance(mapping, Mapping) or set(mapping) != set(MECHANISMS):
        raise ValueError("Supply a named probability for each N/O/V/B mechanism")
    prior = {}
    for state in MECHANISMS:
        value = mapping[state]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Probabilities must be numeric masses")
        prior[state] = float(value)
    masses = np.asarray(list(prior.values()), dtype=float)
    if (
        not np.isfinite(masses).all()
        or (masses < 0).any()
        or not np.isclose(masses.sum(), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Probabilities must be finite, nonnegative and sum to one")
    return prior
