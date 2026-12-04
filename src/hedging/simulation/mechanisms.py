"""Independent N/O/V/B dynamics for the calibrated location/scale family."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .innovations import InnovationSampler

__all__ = [
    "MechanismInputs",
    "MechanismPath",
    "Mechanism",
    "normal",
    "outliers",
    "volatility_episodes",
    "beta_jumps",
]


@dataclass(frozen=True)
class MechanismInputs:
    """A sampled anchor and private streams, without other mechanisms' state.

    Arrivals and sizes have separate streams, allocated before any mechanism
    runs. N uses neither stream; V uses only arrivals. A compatible replacement
    retains its state's available streams and the fixed path-level label.
    """

    n_sessions: int
    base_beta: float
    residual_scale: float
    arrival_rng: np.random.Generator | None
    size_rng: np.random.Generator | None
    innovations: InnovationSampler
    market_variance: np.ndarray | None = None


@dataclass(frozen=True)
class MechanismPath:
    """Session arrays used in y = beta*x + residual_multiplier*epsilon + shock."""

    beta: np.ndarray
    shock_start: np.ndarray
    additive_shock: np.ndarray
    residual_multiplier: np.ndarray
    beta_jump: np.ndarray


Mechanism = Callable[[MechanismInputs], MechanismPath]


def normal(inputs: MechanismInputs) -> MechanismPath:
    """Constant beta with ordinary shared residual innovations."""
    n = inputs.n_sessions
    return MechanismPath(
        beta=np.full(n, inputs.base_beta),
        shock_start=np.zeros(n, dtype=bool),
        additive_shock=np.zeros(n),
        residual_multiplier=np.ones(n),
        beta_jump=np.zeros(n),
    )


def _episode_indices(arrivals, duration):
    positions = np.arange(len(arrivals))
    latest = np.maximum.accumulate(np.where(arrivals, positions, -1))
    active = (latest >= 0) & (positions - latest < duration)
    return active, latest


def outliers(
    inputs: MechanismInputs, *, probability: float, duration: int, scale: float
) -> MechanismPath:
    """A new arrival replaces any unfinished additive residual episode."""
    if inputs.arrival_rng is None or inputs.size_rng is None:
        raise ValueError("Outliers require independent arrival and size streams")
    baseline = normal(inputs)
    starts = inputs.arrival_rng.random(inputs.n_sessions) < probability
    active, latest = _episode_indices(starts, duration)
    sizes = (
        inputs.residual_scale
        * scale
        * inputs.innovations(inputs.size_rng, inputs.n_sessions)
    )
    additive = np.zeros(inputs.n_sessions)
    additive[active] = sizes[latest[active]]
    return MechanismPath(
        baseline.beta,
        starts,
        additive,
        baseline.residual_multiplier,
        baseline.beta_jump,
    )


def volatility_episodes(
    inputs: MechanismInputs, *, probability: float, duration: int, multiplier: float
) -> MechanismPath:
    """Residual-scale episodes restart on another arrival."""
    if inputs.arrival_rng is None:
        raise ValueError("Volatility episodes require an arrival stream")
    baseline = normal(inputs)
    starts = inputs.arrival_rng.random(inputs.n_sessions) < probability
    active, _ = _episode_indices(starts, duration)
    multipliers = np.ones(inputs.n_sessions)
    multipliers[active] = multiplier
    return MechanismPath(
        baseline.beta,
        starts,
        baseline.additive_shock,
        multipliers,
        baseline.beta_jump,
    )


def beta_jumps(
    inputs: MechanismInputs, *, probability: float, sd: float, half_life: float
) -> MechanismPath:
    """Centered beta jumps with exponential decay toward the sampled anchor."""
    if inputs.arrival_rng is None or inputs.size_rng is None:
        raise ValueError("Beta jumps require independent arrival and size streams")
    baseline = normal(inputs)
    starts = inputs.arrival_rng.random(inputs.n_sessions) < probability
    jumps = np.where(
        starts, sd * inputs.innovations(inputs.size_rng, inputs.n_sessions), 0.0
    )
    rho = 2.0 ** (-1.0 / half_life)
    beta = baseline.beta.copy()
    deviation = 0.0
    for i, jump in enumerate(jumps):
        deviation = rho * deviation + jump
        beta[i] += deviation
    return MechanismPath(
        beta,
        starts,
        baseline.additive_shock,
        baseline.residual_multiplier,
        jumps,
    )
