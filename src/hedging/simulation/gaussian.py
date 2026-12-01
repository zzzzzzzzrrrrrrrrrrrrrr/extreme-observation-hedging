"""Gaussian baseline for paired N/O/V/B paths calibrated to stock–market data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
import json
from math import isfinite
from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.domain import TradingCalendar, prepare_observations

from .contracts import SimulationOutput

if TYPE_CHECKING:
    from .calibration import CalibrationResult

__all__ = ["SimulatedFamily", "SimulationSettings", "simulate_family"]

# This version tag is part of the published M2 generation digest.
_DGP_VERSION = "simulate_family/v1"
_SIGNED_DGP_VERSION = "simulate_family/nonoverlap-signed/v1"


@dataclass(frozen=True, kw_only=True)
class SimulationSettings:
    """Explicit candidate settings for a zero-intercept excess-return generator.

    Probabilities are per-session Bernoulli arrival probabilities conditional
    on the path's mechanism. The default uses centered Gaussian magnitudes
    and restarts residual-shock and volatility episodes on any arrival.
    The nonoverlap_signed protocol assigns equiprobable signs to fixed
    magnitudes and allows those episodes to start only when inactive.
    Each settings object specifies one magnitude and duration per mechanism.
    In the signed protocol beta_jump_sd is the magnitude (also the SD) of
    a signed beta jump. Positive infinite beta half-life gives permanent jumps.
    RF is a constant decimal simple return used to check total returns.
    """

    warmup_sessions: int
    sample_sessions: int
    residual_scale: Literal["residual_sd", "residual_mad"]
    outlier_probability: float
    outlier_duration: int
    outlier_scale: float
    volatility_probability: float
    volatility_duration: int
    volatility_multiplier: float
    beta_jump_probability: float
    beta_jump_sd: float
    beta_half_life: float
    risk_free_return: float
    shock_protocol: Literal["restart_gaussian", "nonoverlap_signed"] = (
        "restart_gaussian"
    )

    def __post_init__(self):
        if self.shock_protocol not in ("restart_gaussian", "nonoverlap_signed"):
            raise ValueError("Choose a supported shock protocol.")
        for name in (
            "warmup_sessions",
            "sample_sessions",
            "outlier_duration",
            "volatility_duration",
        ):
            value = getattr(self, name)
            minimum = 0 if name == "warmup_sessions" else 1
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.residual_scale not in ("residual_sd", "residual_mad"):
            raise ValueError(
                "Choose residual_sd or residual_mad from the calibrated pair"
            )
        for name in (
            "outlier_probability",
            "volatility_probability",
            "beta_jump_probability",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be a probability in [0, 1]")
        for name in (
            "outlier_scale",
            "volatility_multiplier",
            "beta_jump_sd",
            "beta_half_life",
            "risk_free_return",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be numeric")
            if name == "beta_half_life" and value == np.inf:
                continue
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
        if (
            self.outlier_scale <= 0
            or self.beta_jump_sd <= 0
            or self.beta_half_life <= 0
        ):
            raise ValueError(
                "Outlier scale, beta jump SD and beta half-life must be positive"
            )
        if self.volatility_multiplier <= 1 or self.risk_free_return < -1:
            raise ValueError(
                "Require volatility_multiplier > 1 and risk_free_return >= -1"
            )


@dataclass(frozen=True)
class SimulatedFamily(SimulationOutput):
    """Gaussian output with its sampled calibration anchor and replay settings."""

    first_signal_session: int
    seed: int
    settings: SimulationSettings
    calibration_id: str
    calibration_source_id: str
    source_series_id: int | str
    source_session: pd.Timestamp
    base_beta: float
    base_residual_scale: float
    market_sd: float


def _public_keys(tokens, entropy):
    keys = {}
    for mechanism, token in tokens.items():
        if isinstance(token, Integral) and not isinstance(token, bool):
            token = int(token)
        elif not isinstance(token, str) or not token.strip():
            raise ValueError("Use integer or nonempty string path tokens")
        # Only the private token (not its mechanism or iteration rank) enters
        # this family-specific namespace. The market uses an independent key.
        encoded = json.dumps(token, ensure_ascii=True).encode()
        keys[mechanism] = hashlib.sha256(b"path\0" + entropy + encoded).hexdigest()
    if len(set(keys.values())) != len(keys):
        raise ValueError("Each mechanism variant needs a unique path token")
    return keys


def _identity_scalar(value):
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value).hex()
    return value


def _draw_pair(records, scale, rng):
    if records.empty:
        raise ValueError(f"No usable calibrated stock/month-end pair for {scale}")
    usable_flag = "sd_usable" if scale == "residual_sd" else "mad_usable"
    rows = records[["series_id", "session", "beta_after", scale, usable_flag]]
    if (
        not pd.api.types.is_bool_dtype(rows[usable_flag])
        or rows[usable_flag].isna().any()
    ):
        raise ValueError(
            "Calibration eligibility must be explicit for the requested scale"
        )
    if (
        rows[["series_id", "session"]].isna().any().any()
        or rows.duplicated(["series_id", "session"]).any()
    ):
        raise ValueError("Calibration needs unique, present stock and month-end keys")
    eligible = rows.loc[
        rows[usable_flag]
        & np.isfinite(rows["beta_after"])
        & np.isfinite(rows[scale])
        & rows[scale].gt(0)
    ].sort_values(["series_id", "session"])
    ids = eligible["series_id"].unique()
    if not len(ids):
        raise ValueError(f"No usable calibrated stock/month-end pair for {scale}")
    stock = ids[rng.integers(len(ids))]
    months = eligible.loc[eligible["series_id"].eq(stock)]
    i = rng.integers(len(months))
    return (
        stock,
        months["session"].iloc[i],
        float(months["beta_after"].iloc[i]),
        float(months[scale].iloc[i]),
    )


def _episode_indices(arrivals, duration):
    """Map active sessions to the arrival that supplies their pulse."""
    positions = np.arange(len(arrivals))
    latest = np.maximum.accumulate(np.where(arrivals, positions, -1))
    active = (latest >= 0) & (positions - latest < duration)
    return active, latest


def _nonoverlapping_starts(arrivals, duration):
    starts = np.zeros_like(arrivals)
    next_open = 0
    for position in np.flatnonzero(arrivals):
        if position >= next_open:
            starts[position] = True
            next_open = position + duration
    return starts


def _shock_sizes(rng, magnitude, n, signed):
    if signed:
        return magnitude * rng.choice([-1, 1], size=n)
    return magnitude * rng.standard_normal(n)


def _check_total_return(excess, rf, label, family_id):
    total = excess + rf
    invalid = np.flatnonzero(~np.isfinite(total) | (total < -1.0))
    if invalid.size:
        i = invalid[0]
        raise ValueError(
            f"Invalid simulated simple total return {total[i]} for {label}, "
            f"family {family_id!r}, session {i + 1}"
        )


def simulate_family(
    calibration: CalibrationResult,
    scenario: SimulationSettings,
    *,
    family_id: str,
    path_ids: Mapping[str, int | str],
    seed: int,
) -> SimulatedFamily:
    """Draw one family with private caller tokens for the requested variants.

    The same seed and family ID replay shared innovations independently of
    variant order or subset. Give siblings the same family ID throughout
    sample splitting. Match the public path keys to truth via path_manifest.
    Neither private tokens nor the mechanism ordering are published in history. The first
    warm-up return ends at session 1, with its preceding close at 0.
    Consumers pass only the observable history into reference and features.
    Truth columns describe the mechanism on every date, including quiet dates.
    """
    if not isinstance(family_id, str) or not family_id.strip():
        raise ValueError("A family needs a nonempty string identity")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Supply a nonnegative integer seed")
    if (
        not isinstance(path_ids, Mapping)
        or not path_ids
        or set(path_ids).difference(MECHANISMS)
    ):
        raise ValueError(
            "Supply private path tokens keyed by the requested N/O/V/B variants"
        )
    market_sd = float(calibration.market_sd)
    if not isfinite(market_sd) or market_sd <= 0:
        raise ValueError("A family requires a finite, positive calibrated market SD")

    # Python's hash changes across processes. Separate streams also preserve a
    # shared prefix when extending a path or requesting fewer mechanism variants.
    entropy = hashlib.sha256(json.dumps([int(seed), family_id]).encode()).digest()
    keys = _public_keys(path_ids, entropy)
    streams = np.random.SeedSequence(int.from_bytes(entropy, "big")).spawn(8)
    pair_rng, market_rng, noise_rng, o_arrival, o_size, v_arrival, b_arrival, b_size = (
        np.random.default_rng(stream) for stream in streams
    )
    source_id, month, base_beta, scale = _draw_pair(
        calibration.records, scenario.residual_scale, pair_rng
    )
    n = int(scenario.warmup_sessions) + int(scenario.sample_sessions)
    calendar = TradingCalendar(range(1, n + 1), previous_session=0)
    sessions = calendar.sessions
    x = market_sd * market_rng.standard_normal(n)
    epsilon = scale * noise_rng.standard_normal(n)
    _check_total_return(x, scenario.risk_free_return, "market", family_id)
    market = pd.DataFrame(
        {
            "session": sessions,
            "excess_return": x,
            "status": "observed",
            "available_at": sessions,
        }
    )
    market_key = hashlib.sha256(entropy + market_sd.hex().encode()).hexdigest()

    # The same calibration ID must identify a versioned input. Bind both that
    # lineage and the values actually drawn, even when an input ID was reused.
    signed = scenario.shock_protocol == "nonoverlap_signed"
    version = _SIGNED_DGP_VERSION if signed else _DGP_VERSION
    scenario_spec = asdict(scenario)
    if not signed:
        # Preserve the identity of existing experiments using default settings.
        del scenario_spec["shock_protocol"]
    spec = {
        "generator": version,
        "calibration": [calibration.source_id, calibration.artifact_id],
        "draw": [
            _identity_scalar(source_id),
            month.isoformat(),
            base_beta.hex(),
            scale.hex(),
            market_sd.hex(),
        ],
        "scenario": {k: _identity_scalar(v) for k, v in scenario_spec.items()},
        "seed": int(seed),
        "family": family_id,
        "public_keys": keys,
    }
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    digest.update(x.astype("<f8", copy=False).tobytes())
    stocks = []
    labels = []
    for mechanism in MECHANISMS:
        if mechanism not in path_ids:
            continue
        starts = np.zeros(n, dtype=bool)
        additive = np.zeros(n)
        multiplier = np.ones(n)
        jumps = np.zeros(n)
        beta = np.full(n, base_beta)
        if mechanism == "O":
            starts = o_arrival.random(n) < scenario.outlier_probability
            if signed:
                starts = _nonoverlapping_starts(starts, scenario.outlier_duration)
            active, latest = _episode_indices(starts, scenario.outlier_duration)
            sizes = _shock_sizes(o_size, scale * scenario.outlier_scale, n, signed)
            additive[active] = sizes[latest[active]]
        elif mechanism == "V":
            starts = v_arrival.random(n) < scenario.volatility_probability
            if signed:
                starts = _nonoverlapping_starts(starts, scenario.volatility_duration)
            active, _ = _episode_indices(starts, scenario.volatility_duration)
            multiplier[active] = scenario.volatility_multiplier
        elif mechanism == "B":
            starts = b_arrival.random(n) < scenario.beta_jump_probability
            jumps = np.where(
                starts, _shock_sizes(b_size, scenario.beta_jump_sd, n, signed), 0.0
            )
            rho = 2.0 ** (-1.0 / scenario.beta_half_life)
            deviation = 0.0
            for i, jump in enumerate(jumps):
                deviation = rho * deviation + jump
                beta[i] += deviation
        y = beta * x + multiplier * epsilon + additive
        sid = keys[mechanism]
        _check_total_return(
            y, scenario.risk_free_return, f"{mechanism} path {sid!r}", family_id
        )
        # Bind the realized history and supervision across generator revisions.
        for values in (y, beta, starts, additive, multiplier, jumps):
            digest.update(values.astype("<f8", copy=False).tobytes())
        stocks.append(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "session": sessions,
                    "excess_return": y,
                    "status": "observed",
                    "available_at": sessions,
                    "is_terminal": False,
                }
            )
        )
        labels.append(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "session": sessions,
                    "family_id": family_id,
                    "is_warmup": sessions <= scenario.warmup_sessions,
                    "mechanism": mechanism,
                    "true_beta": beta,
                    "shock_start": starts,
                    "additive_shock": additive,
                    "residual_multiplier": multiplier,
                    "beta_jump": jumps,
                }
            )
        )
    history = prepare_observations(
        calendar,
        sorted(keys.values()),
        pd.concat(stocks, ignore_index=True),
        market,
        market_id=f"sim-{market_key}",
    )
    generation_id = digest.hexdigest()
    truth = pd.concat(labels, ignore_index=True)
    first_signal = int(scenario.warmup_sessions) + 1
    # Expectations come from the request and clock, independently of rows emitted.
    path_manifest = pd.DataFrame(
        {
            "series_id": list(keys.values()),
            "family_id": family_id,
            "mechanism": list(keys),
            "first_session": 1,
            "first_signal_session": first_signal,
            "last_session": n,
            "clock_id": calendar.clock_id,
        }
    ).sort_values("series_id", ignore_index=True)
    return SimulatedFamily(
        history=history,
        truth=truth,
        generation_id=generation_id,
        dgp_id="gaussian",
        dgp_version=version,
        innovation_group_id=f"gaussian-streams/{entropy.hex()}",
        path_manifest=path_manifest,
        first_signal_session=first_signal,
        family_id=family_id,
        seed=int(seed),
        settings=scenario,
        calibration_id=calibration.artifact_id,
        calibration_source_id=calibration.source_id,
        source_series_id=source_id,
        source_session=month,
        base_beta=base_beta,
        base_residual_scale=scale,
        market_sd=market_sd,
    )
