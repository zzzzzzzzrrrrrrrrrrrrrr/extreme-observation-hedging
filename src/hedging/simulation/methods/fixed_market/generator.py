"""Paired isolated interventions on a dated, fixed market design."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd

from hedging.domain import TradingCalendar, prepare_observations
from hedging.simulation import FamilyRequest, SimulationOutput

from .background import FixedDesignBackground, market_state
from .frozen import DGP_ID, DGP_VERSION, FrozenStockLaw
from .interventions import stock_return
from .marks import event_scale
from .paths import MechanismPath


class OnsetCollision(ValueError):
    """Reject this candidate for every sibling; the background jumped on the onset."""


def paired_paths(
    x, epsilon, beta, background_jumps, onset, marks, rng, rf=0.0, v_stress=None
):
    """Isolate each mechanism with identical prehistory and empirical marks.

    The onset is a zero-based market-session position. Stress specifies peak
    residual SD relative to N, while the empirical V mark is in variance units.
    """
    size = len(x)
    if not 22 <= onset < size or not (len(epsilon) == len(background_jumps) == size):
        raise ValueError("Require aligned arrays and at least 22 pre-onset sessions")
    if v_stress is not None and not (np.isfinite(v_stress) and v_stress >= 1):
        raise ValueError("A stress multiplier must be a finite SD ratio at least one")
    if background_jumps[onset]:
        raise OnsetCollision("Common candidate onset collided with a background jump")
    local = event_scale(x[:onset], stock_return(beta * x[:onset] + epsilon[:onset], rf))
    paths = {}
    ages = np.arange(size - onset)
    for kind in ("B", "O", "V", "N"):
        start = np.zeros(size, dtype=bool)
        jump, shock = np.zeros((2, size))
        multiplier = np.ones(size)
        if kind != "N":
            start[onset] = True
            a, tail, _ = (v.item() for v in marks.draw(kind, 1, rng))
            if kind == "B":
                jump[onset:] = a * np.exp2(-ages / tail)
            elif kind == "O":
                shock[onset] = local * a
                if onset + 1 < size and not background_jumps[onset + 1]:
                    shock[onset + 1] = -shock[onset] * tail
            else:
                peak = a if v_stress is None else v_stress**2 - 1
                multiplier[onset:] = np.sqrt(1 + peak * np.exp2(-ages / tail))
        paths[kind] = MechanismPath(beta + jump, start, shock, multiplier, jump)
    return paths


@dataclass(frozen=True)
class FixedMarketFamily:
    """Bind a private training anchor and a contiguous development SPY window.

    Pass this callable to run_monte_carlo. The optional preceding_market array
    contains up to 20 immediately preceding excess returns for spill initialization.
    """

    law: FrozenStockLaw
    market: pd.Series
    base_beta: float
    residual_scale: float
    onset: int
    previous_session: pd.Timestamp
    preceding_market: tuple = ()
    rf: float = 0.0
    v_stress: float | None = None

    def __call__(self, *, family_id, path_ids, seed):
        request = FamilyRequest(family_id, seed, path_ids)
        calendar = TradingCalendar(
            self.market.index, previous_session=self.previous_session
        )
        sessions = calendar.sessions
        if (
            not isinstance(sessions, pd.DatetimeIndex)
            or sessions[0].year < 2006
            or sessions[-1].year > 2014
        ):
            raise ValueError("Supply a bounded development market calendar (2006–2014)")
        x = self.market.to_numpy(dtype=float)
        if not (
            np.isfinite(self.base_beta)
            and np.isfinite(self.residual_scale)
            and self.residual_scale > 0
            and np.isfinite(self.rf)
        ):
            raise ValueError("Invalid training anchor or risk-free return")
        if (
            np.any(x + self.rf < -1)
            or isinstance(self.onset, bool)
            or not isinstance(self.onset, (int, np.integer))
        ):
            raise ValueError("Invalid market return or intervention position")
        if len(set(request.path_ids.values())) != len(request.path_ids):
            raise ValueError("Use distinct private path tokens")

        def hashed(*values):
            return hashlib.sha256(
                json.dumps(values, sort_keys=True).encode()
            ).hexdigest()

        entropy = hashed(int(seed), family_id)
        rng = np.random.default_rng(int(entropy, 16))
        spill, z, lagged_var = market_state(
            x, self.law.market_sd, self.preceding_market
        )
        design = FixedDesignBackground(
            x, spill, z, lagged_var, self.law.volatility, self.law.jumps
        )
        bg, hits = design.draw_with_flags(rng)
        epsilon = self.residual_scale * bg.stock_innovations
        paths = paired_paths(
            x,
            epsilon,
            self.base_beta,
            hits,
            self.onset,
            self.law.marks,
            rng,
            self.rf,
            self.v_stress,
        )
        market = pd.DataFrame(
            dict(
                session=sessions,
                excess_return=x,
                status="observed",
                available_at=sessions,
            )
        )
        truth, stocks, lives = [], [], []
        version = (
            DGP_VERSION
            if self.v_stress is None
            else f"{DGP_VERSION}/V-sd-{float(self.v_stress).hex()}"
        )
        generation = hashlib.sha256(
            hashed(
                self.law.fit_id,
                version,
                entropy,
                calendar.clock_id,
                float(self.base_beta),
                float(self.residual_scale),
                int(self.onset),
                float(self.rf),
                list(map(float, self.preceding_market)),
                dict(request.path_ids),
            ).encode()
        )
        generation.update(x.astype("<f8").tobytes())
        for kind, token in sorted(request.path_ids.items()):
            sid = hashed(entropy, token)
            path = paths[kind]
            y = stock_return(
                path.beta * x
                + path.residual_multiplier * epsilon
                + path.additive_shock,
                self.rf,
            )
            for arr in (
                y,
                path.beta,
                path.shock_start,
                path.additive_shock,
                path.residual_multiplier,
                path.beta_jump,
            ):
                generation.update(arr.astype("<f8").tobytes())
            stocks.append(
                market.assign(series_id=sid, excess_return=y, is_terminal=False)
            )
            truth.append(
                pd.DataFrame(
                    dict(
                        series_id=sid,
                        session=sessions,
                        family_id=family_id,
                        mechanism=kind,
                        true_beta=path.beta,
                        shock_start=path.shock_start,
                        additive_shock=path.additive_shock,
                        residual_multiplier=path.residual_multiplier,
                        beta_jump=path.beta_jump,
                        is_warmup=np.arange(len(x)) < self.onset,
                    )
                )
            )
            lives.append(
                dict(
                    series_id=sid,
                    family_id=family_id,
                    mechanism=kind,
                    first_session=sessions[0],
                    first_signal_session=sessions[self.onset],
                    last_session=sessions[-1],
                    clock_id=calendar.clock_id,
                )
            )
        history = prepare_observations(
            calendar,
            sorted(row["series_id"] for row in lives),
            pd.concat(stocks),
            market,
            market_id="fixed-real-SPY",
        )
        return SimulationOutput(
            history,
            pd.concat(truth, ignore_index=True),
            generation.hexdigest(),
            pd.DataFrame(lives),
            family_id,
            dgp_id=DGP_ID,
            dgp_version=version,
            innovation_group_id=f"fixed-market/{entropy}",
        )
