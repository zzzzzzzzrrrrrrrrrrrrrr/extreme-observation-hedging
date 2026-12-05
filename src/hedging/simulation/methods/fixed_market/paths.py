"""Path records for the fixed-market generating law."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BackgroundPath:
    """Shared market excess returns, unit-scale stock shocks and predictable variance."""

    market: np.ndarray
    stock_innovations: np.ndarray
    market_variance: np.ndarray


@dataclass(frozen=True)
class MechanismPath:
    """Session arrays used in y = beta*x + residual_multiplier*epsilon + shock."""

    beta: np.ndarray
    shock_start: np.ndarray
    additive_shock: np.ndarray
    residual_multiplier: np.ndarray
    beta_jump: np.ndarray
