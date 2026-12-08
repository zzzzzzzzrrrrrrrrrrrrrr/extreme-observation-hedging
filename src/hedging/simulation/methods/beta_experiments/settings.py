"""Settings and scenario registry for the three paired beta-hedging experiments.

The experiments follow the Monte Carlo methodology note (8 December 2026):

* N, experiment 1: random-walk beta with Gaussian residuals (clean baseline);
* O, experiment 2: the same beta path with temporary observation shocks;
* B, experiment 3: the same beta path plus one permanent jump at the event;
* V, optional: a variance-matched Gaussian sensitivity check for experiment 2.

All parameters are proposed values, not team-approved calibrations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from numbers import Integral, Real
from types import MappingProxyType
from typing import Literal

__all__ = [
    "PILOT",
    "ExperimentSettings",
    "scenario_grid",
]

ObservationDesign = Literal["mixture", "isolated", "matched"]
_DESIGNS = ("mixture", "isolated", "matched")


@dataclass(frozen=True, kw_only=True)
class ExperimentSettings:
    """True DGP parameters for one experiment cell (never shown to estimators).

    Sessions are 252 clean warm-up returns, one event session (tau = 253) and
    ``post_event_sessions`` later returns. ``state_sd`` is sqrt(q_true) and
    ``residual_sd`` is sqrt(R), both in daily return units.

    The O path uses one of three designs:

    * ``mixture``: from the event on, each session is contaminated with
      probability ``contamination_probability``; a contaminated residual has
      ``contamination_scale`` (k) times the clean scale;
    * ``isolated``: one forced additive shock of ``isolated_shock`` at the event
      and no later contamination;
    * ``matched``: the identification diagnostic A_tau = beta_jump * x_tau, so
      the O and B paths have the same event-day return.

    ``market_sd`` is used only when no historical SPY window is supplied.
    ``event_market_return`` and ``zero_event_residual`` exist for the fixed-event
    pilot and are only allowed with a Gaussian market.
    """

    warmup_sessions: int = 252
    post_event_sessions: int = 60
    alpha: float = 0.0
    initial_beta: float = 1.0
    state_sd: float = 0.02
    residual_sd: float = 0.01
    observation_design: ObservationDesign = "mixture"
    contamination_probability: float = 0.05
    contamination_scale: float = 5.0
    isolated_shock: float = 0.03
    beta_jump: float = 0.5
    market_sd: float = 0.012
    event_market_return: float | None = None
    zero_event_residual: bool = False
    risk_free_return: float = 0.0

    def __post_init__(self):
        for name, minimum in (("warmup_sessions", 1), ("post_event_sessions", 0)):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.observation_design not in _DESIGNS:
            raise ValueError(f"observation_design must be one of {_DESIGNS}")
        if not isinstance(self.zero_event_residual, bool):
            raise ValueError("zero_event_residual must be a boolean")
        numeric = (
            "alpha",
            "initial_beta",
            "state_sd",
            "residual_sd",
            "contamination_probability",
            "contamination_scale",
            "isolated_shock",
            "beta_jump",
            "market_sd",
            "risk_free_return",
        )
        for name in numeric:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be numeric")
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.event_market_return is not None and (
            isinstance(self.event_market_return, bool)
            or not isinstance(self.event_market_return, Real)
            or not isfinite(self.event_market_return)
        ):
            raise ValueError("event_market_return must be finite or None")
        if self.state_sd < 0 or self.residual_sd <= 0 or self.market_sd <= 0:
            raise ValueError("Require state_sd >= 0 and positive residual/market SD")
        if not 0 <= self.contamination_probability <= 1:
            raise ValueError("contamination_probability must be in [0, 1]")
        if self.contamination_scale < 1:
            raise ValueError("contamination_scale (k) must be >= 1")
        if self.risk_free_return < -1:
            raise ValueError("risk_free_return must be >= -1")

    @property
    def n_sessions(self) -> int:
        """Warm-up, event and post-event sessions (313 by default)."""
        return int(self.warmup_sessions) + 1 + int(self.post_event_sessions)

    @property
    def event_index(self) -> int:
        """Zero-based position of the event session tau."""
        return int(self.warmup_sessions)

    @property
    def variance_matched_multiplier(self) -> float:
        """Residual scale whose variance equals the mixture's, R[(1-p)+pk^2]."""
        p, k = self.contamination_probability, self.contamination_scale
        return sqrt((1 - p) + p * k * k)


PILOT = ExperimentSettings(
    state_sd=0.0,
    residual_sd=0.01,
    market_sd=0.012,
    observation_design="isolated",
    isolated_shock=0.03,
    beta_jump=0.5,
    event_market_return=0.06,
    zero_event_residual=True,
)
"""Fixed-event pilot of Section 4: both O and B paths return 9% at the event."""


def scenario_grid(
    base: ExperimentSettings | None = None,
) -> MappingProxyType[str, ExperimentSettings]:
    """The proposed sensitivity cells: p x k for O, and +/- jump sizes for B.

    Every cell keeps the base cell's ordinary parameters, so the same seed and
    market window pair the cells' N paths exactly.
    """
    base = ExperimentSettings() if base is None else base
    cells = {"core": base}
    for p in (0.01, 0.05, 0.10):
        for k in (3.0, 5.0, 8.0):
            cells[f"mixture-p{p:g}-k{k:g}"] = replace(
                base,
                observation_design="mixture",
                contamination_probability=p,
                contamination_scale=k,
            )
    for size in (0.1, 0.25, 0.5):
        for sign, label in ((1.0, "up"), (-1.0, "down")):
            cells[f"jump-{label}-{size:g}"] = replace(base, beta_jump=sign * size)
    return MappingProxyType(cells)
