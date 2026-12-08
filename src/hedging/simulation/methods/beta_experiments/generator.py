"""Paired N/O/V/B paths for the three-experiment beta-hedging Monte Carlo design.

DGP, per path and session t (one stock, suppressed indices):

    beta_t = beta_{t-1} + state_sd * u_t + J_t
    y_t    = alpha + beta_t * x_t + m_t * residual_sd * z_t + A_t

u and z are standard normal and shared by every path of a family; x is a
historical SPY excess-return window (or Gaussian for unit tests). The paths
differ only in J (B: one permanent jump at the event), A (O: observation
shocks after the warm-up) and m (V: variance-matched residual scale).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np
import pandas as pd

from hedging.domain import TradingCalendar, prepare_observations
from hedging.simulation import FamilyRequest, SimulationOutput

from .settings import ExperimentSettings

__all__ = [
    "DEVELOPMENT_END",
    "DGP_ID",
    "DGP_VERSION",
    "BetaExperimentFamily",
    "ExperimentFamily",
    "draw_market_window",
]

DGP_ID = "beta_experiments"
DGP_VERSION = "beta_experiments/v1"
DEVELOPMENT_END = pd.Timestamp("2014-12-31")
"""Historical market windows must end inside the team's development period."""


@dataclass(frozen=True)
class ExperimentFamily(SimulationOutput):
    """A verified family plus the settings and event session that produced it."""

    seed: int
    settings: ExperimentSettings
    event_session: object


def draw_market_window(
    market: pd.Series, settings: ExperimentSettings, rng: np.random.Generator
) -> tuple[pd.Series, pd.Timestamp]:
    """Pick one contiguous window of ``settings.n_sessions`` market returns.

    Returns the window and its preceding close, ready for BetaExperimentFamily.
    Draw a new window per replication; share it across cells to pair them.
    """
    n = settings.n_sessions
    if not isinstance(market.index, pd.DatetimeIndex) or len(market) < n + 1:
        raise ValueError("Supply a dated market series longer than one window")
    start = int(rng.integers(1, len(market) - n + 1))
    return market.iloc[start : start + n], market.index[start - 1]


def _hash(*values) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _check_total(values, rf, label, family_id):
    total = values + rf
    bad = np.flatnonzero(~np.isfinite(total) | (total < -1.0))
    if bad.size:
        raise ValueError(
            f"Invalid simulated total return {total[bad[0]]} for {label}, "
            f"family {family_id!r}, position {bad[0]}"
        )


@dataclass(frozen=True)
class BetaExperimentFamily:
    """Bind one experiment cell (and optionally a SPY window) for run_monte_carlo.

    Families with the same seed and market window share u, z and the
    contamination draws, whatever their family ID or cell, so the cells of
    scenario_grid are paired. Use different seeds for independent replications.
    """

    settings: ExperimentSettings
    market: pd.Series | None = None
    previous_session: pd.Timestamp | None = None

    def __post_init__(self):
        s = self.settings
        if not isinstance(s, ExperimentSettings):
            raise ValueError("Supply ExperimentSettings")
        if self.market is None:
            if self.previous_session is not None:
                raise ValueError("A previous session needs a market window")
            return
        if s.event_market_return is not None or s.zero_event_residual:
            raise ValueError("Pilot event overrides need the Gaussian market")
        index = self.market.index
        if (
            not isinstance(index, pd.DatetimeIndex)
            or len(self.market) != s.n_sessions
            or self.previous_session is None
        ):
            raise ValueError(
                "Supply a dated window of n_sessions returns and its previous close"
            )
        if index[-1] > DEVELOPMENT_END:
            raise ValueError("Market windows must end by 2014 (development data)")
        if not np.isfinite(self.market.to_numpy(dtype=float)).all():
            raise ValueError("Market returns must be finite")

    def __call__(self, *, family_id, path_ids, seed) -> ExperimentFamily:
        request = FamilyRequest(family_id, seed, path_ids)
        if len(set(request.path_ids.values())) != len(request.path_ids):
            raise ValueError("Use distinct private path tokens")
        s = self.settings
        n, tau = s.n_sessions, s.event_index

        # Shared draws depend on the seed only, so cells pair across families.
        entropy = hashlib.sha256(json.dumps([DGP_ID, int(seed)]).encode()).digest()
        market_rng, state_rng, noise_rng, contamination_rng = (
            np.random.default_rng(stream)
            for stream in np.random.SeedSequence(int.from_bytes(entropy, "big")).spawn(
                4
            )
        )
        if self.market is None:
            calendar = TradingCalendar(range(1, n + 1), previous_session=0)
            x = s.market_sd * market_rng.standard_normal(n)
            if s.event_market_return is not None:
                x[tau] = s.event_market_return
            market_id = "gaussian-market"
        else:
            calendar = TradingCalendar(
                self.market.index, previous_session=self.previous_session
            )
            x = self.market.to_numpy(dtype=float).copy()
            market_id = "historical-SPY"
        sessions = calendar.sessions
        _check_total(x, s.risk_free_return, "market", family_id)

        u = state_rng.standard_normal(n)
        z = noise_rng.standard_normal(n)
        if s.zero_event_residual:
            z[tau] = 0.0
        contaminated = contamination_rng.random(n) < s.contamination_probability
        contaminated[:tau] = False  # clean warm-up
        base_beta = s.initial_beta + np.cumsum(s.state_sd * u)
        epsilon = s.residual_sd * z
        after = np.arange(n) >= tau

        def path(beta=None, starts=None, additive=None, multiplier=None, jumps=None):
            return dict(
                beta=base_beta if beta is None else beta,
                shock_start=np.zeros(n, bool) if starts is None else starts,
                additive_shock=np.zeros(n) if additive is None else additive,
                residual_multiplier=np.ones(n) if multiplier is None else multiplier,
                beta_jump=np.zeros(n) if jumps is None else jumps,
            )

        event = np.zeros(n, bool)
        event[tau] = True
        if s.observation_design == "mixture":
            o_starts = contaminated
            o_additive = (s.contamination_scale - 1.0) * contaminated * epsilon
        else:
            size = (
                s.isolated_shock
                if s.observation_design == "isolated"
                else s.beta_jump * x[tau]
            )
            o_starts, o_additive = event, np.where(event, size, 0.0)
        paths = {
            "N": path(),
            "O": path(starts=o_starts, additive=o_additive),
            "V": path(
                starts=event,
                multiplier=np.where(after, s.variance_matched_multiplier, 1.0),
            ),
            "B": path(
                beta=base_beta + s.beta_jump * after,
                starts=event,
                jumps=np.where(event, s.beta_jump, 0.0),
            ),
        }

        group = hashlib.sha256(entropy + x.astype("<f8").tobytes()).hexdigest()
        settings_id = {
            k: v if isinstance(v, str) else repr(v) for k, v in asdict(s).items()
        }
        digest = hashlib.sha256(
            _hash(
                DGP_VERSION,
                settings_id,
                entropy.hex(),
                family_id,
                calendar.clock_id,
                market_id,
                dict(request.path_ids),
            ).encode()
        )
        digest.update(x.astype("<f8").tobytes())
        market = pd.DataFrame(
            {
                "session": sessions,
                "excess_return": x,
                "status": "observed",
                "available_at": sessions,
            }
        )
        stocks, truth, lives = [], [], []
        for mechanism, token in sorted(request.path_ids.items()):
            p = paths[mechanism]
            y = (
                s.alpha
                + p["beta"] * x
                + p["residual_multiplier"] * epsilon
                + p["additive_shock"]
            )
            sid = _hash(entropy.hex(), family_id, token)
            _check_total(y, s.risk_free_return, f"{mechanism} path", family_id)
            for values in (y, *p.values()):
                digest.update(np.asarray(values, "<f8").tobytes())
            stocks.append(
                market.assign(series_id=sid, excess_return=y, is_terminal=False)
            )
            truth.append(
                pd.DataFrame(
                    {
                        "series_id": sid,
                        "session": sessions,
                        "family_id": family_id,
                        "mechanism": mechanism,
                        "true_beta": p["beta"],
                        "shock_start": p["shock_start"],
                        "additive_shock": p["additive_shock"],
                        "residual_multiplier": p["residual_multiplier"],
                        "beta_jump": p["beta_jump"],
                        "is_warmup": ~after,
                        "is_event": event,
                    }
                )
            )
            lives.append(
                {
                    "series_id": sid,
                    "family_id": family_id,
                    "mechanism": mechanism,
                    "first_session": sessions[0],
                    "first_signal_session": sessions[tau],
                    "last_session": sessions[-1],
                    "clock_id": calendar.clock_id,
                }
            )
        history = prepare_observations(
            calendar,
            sorted(row["series_id"] for row in lives),
            pd.concat(stocks, ignore_index=True),
            market,
            market_id=f"{market_id}-{group[:16]}",
        )
        return ExperimentFamily(
            history,
            pd.concat(truth, ignore_index=True),
            digest.hexdigest(),
            pd.DataFrame(lives),
            family_id,
            dgp_id=DGP_ID,
            dgp_version=DGP_VERSION,
            innovation_group_id=f"beta-experiments/{group}",
            seed=int(seed),
            settings=s,
            event_session=sessions[tau],
        )
