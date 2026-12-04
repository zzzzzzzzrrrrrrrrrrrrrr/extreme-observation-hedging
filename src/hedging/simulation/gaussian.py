"""Gaussian baseline for paired N/O/V/B paths calibrated to stock–market data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.domain import TradingCalendar, prepare_observations

from .contracts import SimulationOutput
from .innovations import BackgroundSampler, InnovationSampler, standard_normal
from .mechanisms import (
    Mechanism,
    MechanismInputs,
    MechanismPath,
    beta_jumps,
    normal,
    outliers,
    volatility_episodes,
)

if TYPE_CHECKING:
    from .calibration import CalibrationResult

__all__ = ["SimulatedFamily", "SimulationSettings", "simulate_family"]

# This version tag is part of the published M2 generation digest.
_DGP_VERSION = "simulate_family/v1"


@dataclass(frozen=True, kw_only=True)
class SimulationSettings:
    """Explicit candidate settings for a zero-intercept excess-return generator.

    Probabilities are per-session Bernoulli arrival probabilities conditional
    on the path's mechanism. Outlier magnitudes are centered Gaussian draws
    in multiples of the selected residual scale. Each arrival starts a fresh
    episode of the specified duration, replacing any unfinished episode.
    Volatility episodes use a fixed multiplier and restart on another arrival.
    Beta jumps have centered Gaussian sizes in beta units. Their half-life
    is measured in market sessions; positive infinity gives permanent jumps.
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

    def __post_init__(self):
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
    """Calibrated family with its sampled anchor and baseline scenario settings."""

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
    component_settings: Mapping[str, str | int | float | bool | None] | None = None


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


def _mechanism_arrays(path: MechanismPath, n: int):
    names = (
        "beta",
        "shock_start",
        "additive_shock",
        "residual_multiplier",
        "beta_jump",
    )
    arrays = tuple(np.asarray(getattr(path, name)) for name in names)
    if any(values.shape != (n,) for values in arrays):
        raise ValueError("A mechanism must return one value per requested session")
    if arrays[1].dtype != np.dtype(bool) or any(
        not np.isfinite(values).all() for values in arrays
    ):
        raise ValueError("A mechanism needs finite values and boolean shock starts")
    return arrays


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
    innovations: InnovationSampler = standard_normal,
    background: BackgroundSampler | None = None,
    mechanisms: Mapping[str, Mechanism] | None = None,
    dgp_id: str = "gaussian",
    dgp_version: str = _DGP_VERSION,
    component_settings: Mapping[str, str | int | float | bool | None] | None = None,
) -> SimulatedFamily:
    """Draw one family with private caller tokens for the requested variants.

    The same seed and family ID replay shared innovations independently of
    variant order or subset. Give siblings the same family ID throughout
    sample splitting. Match the public path keys to truth via path_manifest.
    Neither private tokens nor the mechanism ordering are published in history. The first
    warm-up return ends at session 1, with its preceding close at 0.
    Consumers pass only the observable history into reference and features.
    Truth columns describe the mechanism on every date, including quiet dates.

    A background sampler may jointly supply the market, unit stock innovations
    and its pre-session market variance for the mechanism rules.
    Bind compatible innovation/mechanism alternatives at composition time. A
    mechanism mapping replaces only its named entries; other states retain
    their scenario settings. Custom components require an explicit changed
    DGP identity/version identifying their law and configuration. Such a change
    needs its own research protocol; a callable contract does not approve it.
    Supply component_settings with all bound component parameters, even when
    they do not affect the realized path. An explicit empty mapping identifies
    parameter-free components. These scalar settings are retained and bound to
    the generation; arbitrary callables are never introspected.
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
    if not all(
        isinstance(value, str) and value.strip() for value in (dgp_id, dgp_version)
    ):
        raise ValueError("Supply nonempty DGP and version identities")
    if mechanisms is not None and set(mechanisms).difference(MECHANISMS):
        raise ValueError("Replace mechanisms by their N/O/V/B names")
    custom = (
        innovations is not standard_normal or bool(mechanisms) or background is not None
    )
    if custom and (dgp_id, dgp_version) == ("gaussian", _DGP_VERSION):
        raise ValueError(
            "Custom components require an explicit changed DGP identity/version"
        )
    if custom and component_settings is None:
        raise ValueError("Custom components require explicit component_settings")
    if component_settings is not None:
        if not isinstance(component_settings, Mapping) or any(
            not isinstance(key, str)
            or not key.strip()
            or (value is not None and not isinstance(value, (str, int, float, bool)))
            for key, value in component_settings.items()
        ):
            raise ValueError("Component settings require named scalar values")
        component_settings = MappingProxyType(dict(component_settings))
    state_functions: dict[str, Mechanism] = {
        "N": normal,
        "O": partial(
            outliers,
            probability=scenario.outlier_probability,
            duration=scenario.outlier_duration,
            scale=scenario.outlier_scale,
        ),
        "V": partial(
            volatility_episodes,
            probability=scenario.volatility_probability,
            duration=scenario.volatility_duration,
            multiplier=scenario.volatility_multiplier,
        ),
        "B": partial(
            beta_jumps,
            probability=scenario.beta_jump_probability,
            sd=scenario.beta_jump_sd,
            half_life=scenario.beta_half_life,
        ),
    }
    if mechanisms:
        state_functions.update(mechanisms)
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
    mechanism_streams = {
        "N": (None, None),
        "O": (o_arrival, o_size),
        "V": (v_arrival, None),
        "B": (b_arrival, b_size),
    }
    source_id, month, base_beta, scale = _draw_pair(
        calibration.records, scenario.residual_scale, pair_rng
    )
    n = int(scenario.warmup_sessions) + int(scenario.sample_sessions)
    calendar = TradingCalendar(range(1, n + 1), previous_session=0)
    sessions = calendar.sessions
    market_variance = None
    if background is None:
        x = market_sd * innovations(market_rng, n)
        epsilon = scale * innovations(noise_rng, n)
    else:
        draw = background(market_rng, noise_rng, n, market_sd)
        x = np.asarray(draw.market, dtype=float)
        epsilon = scale * np.asarray(draw.stock_innovations, dtype=float)
        market_variance = np.asarray(draw.market_variance, dtype=float)
        if (
            market_variance.shape != (n,)
            or not np.isfinite(market_variance).all()
            or (market_variance <= 0).any()
        ):
            raise ValueError(
                "Supply one finite positive predictable market variance per session"
            )
    if x.shape != (n,) or epsilon.shape != (n,):
        raise ValueError("Innovations must supply one value per requested session")
    _check_total_return(x, scenario.risk_free_return, "market", family_id)
    market = pd.DataFrame(
        {
            "session": sessions,
            "excess_return": x,
            "status": "observed",
            "available_at": sessions,
        }
    )
    market_identity = entropy + market_sd.hex().encode()
    if background is not None or innovations is not standard_normal:
        # A changed distribution can change the market realization while
        # preserving its underlying primitive innovation group.
        market_identity += x.astype("<f8", copy=False).tobytes()
    market_key = hashlib.sha256(market_identity).hexdigest()

    # The same calibration ID must identify a versioned input. Bind both that
    # lineage and the values actually drawn, even when an input ID was reused.
    spec = {
        "generator": _DGP_VERSION,
        "calibration": [calibration.source_id, calibration.artifact_id],
        "draw": [
            _identity_scalar(source_id),
            month.isoformat(),
            base_beta.hex(),
            scale.hex(),
            market_sd.hex(),
        ],
        "scenario": {k: _identity_scalar(v) for k, v in asdict(scenario).items()},
        "seed": int(seed),
        "family": family_id,
        "public_keys": keys,
    }
    if (dgp_id, dgp_version) != ("gaussian", _DGP_VERSION):
        spec["components"] = {"dgp_id": dgp_id, "dgp_version": dgp_version}
    if component_settings is not None:
        spec["component_settings"] = dict(component_settings)
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    digest.update(x.astype("<f8", copy=False).tobytes())
    if market_variance is not None:
        digest.update(market_variance.astype("<f8", copy=False).tobytes())
    stocks = []
    labels = []
    for mechanism in MECHANISMS:
        if mechanism not in path_ids:
            continue
        arrival_rng, size_rng = mechanism_streams[mechanism]
        path = state_functions[mechanism](
            MechanismInputs(
                n, base_beta, scale, arrival_rng, size_rng, innovations, market_variance
            )
        )
        beta, starts, additive, multiplier, jumps = _mechanism_arrays(path, n)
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
        if market_variance is not None:
            labels[-1]["market_variance"] = market_variance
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
        dgp_id=dgp_id,
        dgp_version=dgp_version,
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
        component_settings=component_settings,
    )
