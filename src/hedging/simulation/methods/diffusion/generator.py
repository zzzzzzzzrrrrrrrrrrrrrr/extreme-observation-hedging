"""Paired interventions on a conditional diffusion background and fixed market."""

from dataclasses import dataclass
import hashlib
import json
from typing import Protocol

import numpy as np
import pandas as pd

from hedging.domain import TradingCalendar, prepare_observations
from hedging.simulation import FamilyRequest, SimulationOutput

from .ddpm import ConditionalDDPM

__all__ = ["DiffusionFamily"]


class _Marks(Protocol):
    def draw(self, kind: str, size: int, rng: np.random.Generator) -> tuple: ...


def _digest(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _stock_return(y, rf):
    """The pilot's C1 monotone total-return map, identity down to -95%."""
    y = np.asarray(y, dtype=float)
    total = y + rf
    mask = total < -0.95
    out = y.copy()
    out[mask] = -1 + 0.05 / (1 + (-0.95 - total[mask]) / 0.05) - rf
    if not np.isfinite(out).all() or np.any(out[mask] + rf <= -1):
        raise FloatingPointError("Physical return floor lost to numerical saturation")
    return out


def _paired_paths(x, epsilon, beta, onset, marks, rng, rf, v_stress):
    # The O mark uses only pre-onset observed residuals from an OLS with intercept.
    prior = _stock_return(beta * x[:onset] + epsilon[:onset], rf)
    design = np.column_stack([np.ones(onset), x[:onset]])
    residual = prior - design @ np.linalg.lstsq(design, prior, rcond=None)[0]
    local = np.sqrt(np.pi / 2 * np.mean(abs(residual[-21:-1] * residual[-20:])))
    size = len(x)
    ages = np.arange(size - onset)
    paths = {}
    # Draw every intervention in this order, independent of requested siblings.
    for kind in ("B", "O", "V", "N"):
        start = np.zeros(size, dtype=bool)
        jump, shock = np.zeros((2, size))
        multiplier = np.ones(size)
        if kind != "N":
            start[onset] = True
            amplitude, tail, _ = (
                np.asarray(value).item() for value in marks.draw(kind, 1, rng)
            )
            if not np.isfinite(amplitude) or not np.isfinite(tail):
                raise ValueError("Intervention marks must be finite")
            if kind == "B":
                if tail <= 0:
                    raise ValueError("Beta half-life must be positive")
                jump[onset:] = amplitude * np.exp2(-ages / tail)
            elif kind == "O":
                if not 0 <= tail <= 1:
                    raise ValueError("Outlier reversal fraction must lie in [0, 1]")
                shock[onset] = local * amplitude
                if onset + 1 < size:
                    shock[onset + 1] = -shock[onset] * tail
            else:
                if amplitude < 0 or tail <= 0:
                    raise ValueError(
                        "Variance marks require nonnegative gain and positive half-life"
                    )
                peak = amplitude if v_stress is None else v_stress**2 - 1
                multiplier[onset:] = np.sqrt(1 + peak * np.exp2(-ages / tail))
        paths[kind] = dict(
            beta=beta + jump,
            shock_start=start,
            additive_shock=shock,
            residual_multiplier=multiplier,
            beta_jump=jump,
        )
    return paths


@dataclass(frozen=True, kw_only=True)
class DiffusionFamily:
    """Bind a fitted background and explicit marks to a dated market window.

    Marks implement draw(kind, size, rng), returning amplitude, half-life (or
    reversal fraction for O), and subtype arrays. marks_id names that fitted
    intervention population independently of model_id. No frozen peer law is
    required. The background is generated before interventions and receives no
    intervention feedback. The explicit return map matches the recorded pilot;
    true_beta describes the latent linear relation before that map.
    """

    model: ConditionalDDPM
    marks: _Marks
    marks_id: str
    market: pd.Series
    base_beta: float
    residual_scale: float
    onset: int
    previous_session: pd.Timestamp
    preceding_market: tuple
    model_id: str
    market_id: str = "fixed-real-SPY"
    rf: float = 0.0
    v_stress: float | None = None

    def __call__(self, *, family_id, path_ids, seed):
        request = FamilyRequest(family_id, seed, path_ids)
        if len(set(request.path_ids.values())) != len(request.path_ids):
            raise ValueError("Private path tokens must be distinct")
        for name in ("model_id", "marks_id", "market_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Supply a nonempty {name}")
        if (
            not np.isfinite([self.base_beta, self.residual_scale, self.rf]).all()
            or self.residual_scale <= 0
        ):
            raise ValueError("Require finite beta/risk-free return and positive scale")
        calendar = TradingCalendar(
            self.market.index, previous_session=self.previous_session
        )
        x = self.market.to_numpy(dtype=float)
        if not np.isfinite(x).all() or np.any(x + self.rf < -1):
            raise ValueError("Invalid simple market return")
        if (
            isinstance(self.onset, (bool, np.bool_))
            or not isinstance(self.onset, (int, np.integer))
            or not 22 <= self.onset < len(x)
        ):
            raise ValueError(
                "Require at least 22 pre-onset sessions and an in-window onset"
            )
        if self.v_stress is not None and not (
            np.isfinite(self.v_stress) and self.v_stress >= 1
        ):
            raise ValueError(
                "Variance stress must be a finite SD multiplier at least one"
            )
        entropy = _digest(int(seed), family_id)
        bg_seed = int(_digest(entropy, "background"), 16)
        mark_seed = int(_digest(entropy, "interventions"), 16)
        background = self.model.draw(x, self.preceding_market, [bg_seed])[0]
        if np.asarray(background).shape != x.shape or not np.isfinite(background).all():
            raise ValueError(
                "Diffusion must deliver finite background on every requested session"
            )
        epsilon = self.residual_scale * background
        paths = _paired_paths(
            x,
            epsilon,
            self.base_beta,
            self.onset,
            self.marks,
            np.random.default_rng(mark_seed),
            self.rf,
            self.v_stress,
        )
        market = pd.DataFrame(
            dict(
                session=calendar.sessions,
                excess_return=x,
                status="observed",
                available_at=calendar.sessions,
            )
        )
        stocks, truth, lives = [], [], []
        generation = hashlib.sha256(
            _digest(
                self.model_id,
                self.marks_id,
                entropy,
                calendar.clock_id,
                x.tolist(),
                float(self.base_beta),
                float(self.residual_scale),
                int(self.onset),
                list(map(float, self.preceding_market)),
                dict(request.path_ids),
                float(self.rf),
                self.v_stress,
                self.market_id,
            ).encode()
        )
        for kind, token in sorted(request.path_ids.items()):
            path = paths[kind]
            sid = _digest(entropy, token)
            y = _stock_return(
                path["beta"] * x
                + path["residual_multiplier"] * epsilon
                + path["additive_shock"],
                self.rf,
            )
            for array in (y, *path.values()):
                generation.update(array.astype("<f8").tobytes())
            stocks.append(
                market.assign(series_id=sid, excess_return=y, is_terminal=False)
            )
            truth.append(
                pd.DataFrame(
                    dict(
                        series_id=sid,
                        session=calendar.sessions,
                        family_id=family_id,
                        mechanism=kind,
                        true_beta=path["beta"],
                        beta_jump=path["beta_jump"],
                        residual_multiplier=path["residual_multiplier"],
                        additive_shock=path["additive_shock"],
                        shock_start=path["shock_start"],
                        is_warmup=np.arange(len(x)) < self.onset,
                    )
                )
            )
            lives.append(
                dict(
                    series_id=sid,
                    family_id=family_id,
                    mechanism=kind,
                    first_session=calendar.sessions[0],
                    first_signal_session=calendar.sessions[self.onset],
                    last_session=calendar.sessions[-1],
                    clock_id=calendar.clock_id,
                )
            )
        history = prepare_observations(
            calendar,
            sorted(row["series_id"] for row in lives),
            pd.concat(stocks),
            market,
            market_id=self.market_id,
        )
        return SimulationOutput(
            history,
            pd.concat(truth, ignore_index=True),
            generation.hexdigest(),
            pd.DataFrame(lives),
            family_id,
            dgp_id="research-conditional-ddpm",
            dgp_version="scalar-ar-mlp-v1",
            innovation_group_id="ddpm/" + entropy,
        )
