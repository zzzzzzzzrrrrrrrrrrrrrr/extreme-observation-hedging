"""Asymmetric market variance, unit-variance Student stock noise and crisis arrivals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import hashlib

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.special import ndtr, stdtrit

from .innovations import BackgroundPath
from .mechanisms import MechanismInputs, MechanismPath, normal

__all__ = ["MarketFit", "ParametricLaw", "fit_market", "fit_tail_df"]

_DGP_ID = "step7-gjr-t-crisis-pulse"
_DGP_VERSION = "parametric/v1"


def _variances(x, omega, alpha, gamma, beta, first):
    h = np.empty(len(x))
    h[0] = first
    lag = x[:-1]
    if len(lag):
        forcing = omega + (alpha + gamma * (lag < 0)) * lag**2
        h[1:] = lfilter([1.0], [1.0, -beta], forcing, zi=[beta * first])[0]
    return h


@dataclass(frozen=True)
class MarketFit:
    target_variance: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    bank: np.ndarray
    high_variance: float
    high_fraction: float

    @property
    def persistence(self):
        negative_energy = np.mean(np.minimum(self.bank, 0.0) ** 2)
        return float(self.alpha + self.beta + self.gamma * negative_energy)

    def variance_path(self, returns):
        return _variances(
            returns, self.omega, self.alpha, self.gamma, self.beta, self.target_variance
        )


def fit_market(returns) -> MarketFit:
    """Zero-mean Gaussian QML with variance targeting for a signed empirical bank."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1 or len(x) < 50 or not np.isfinite(x).all() or x.std() == 0:
        raise ValueError("Market calibration needs finite, nonconstant daily returns")
    target = x.var(ddof=1)
    scaled = x / np.sqrt(target)
    # The bank can be skewed. Its negative second moment enters the stationarity condition.
    negative_energy = 0.5
    last = np.array([0.04, 0.12, 0.88])
    for _ in range(40):

        def persistence(p):
            return float(p[0] + negative_energy * p[1] + p[2])

        def loss(p):
            h = _variances(scaled, 1 - persistence(p), *p, 1.0)
            if np.min(h) <= 0:
                return 1e8
            return float(np.mean(np.log(h) + scaled**2 / h))

        constraint = {"type": "ineq", "fun": lambda p: 0.9995 - persistence(p)}
        result = minimize(
            loss,
            last,
            method="SLSQP",
            bounds=[(0, 1), (0, 2), (0, 0.9995)],
            constraints=constraint,
            options={"ftol": 1e-11, "maxiter": 250},
        )
        if not result.success:
            raise ArithmeticError(f"GJR variance fit failed: {result.message}")
        last = result.x
        omega = target * (1 - persistence(last))
        h = _variances(x, omega, *last, target)
        z = x / np.sqrt(h)
        bank = np.sort((z - z.mean()) / z.std())
        measured = np.mean(np.minimum(bank, 0) ** 2)
        if abs(measured - negative_energy) < 1e-7:
            break
        negative_energy = measured
    else:
        raise ArithmeticError("Empirical downside moment did not converge")
    bank.setflags(write=False)
    cutoff = float(np.quantile(h, 0.8))
    fit = MarketFit(target, omega, *last, bank, cutoff, float(np.mean(h > cutoff)))
    if not 0 <= fit.persistence < 1 or fit.omega <= 0:
        raise ArithmeticError(
            "Fitted empirical market law must have finite stationary variance"
        )
    return fit


def fit_tail_df(abs_q99: float) -> float:
    """Match the observed absolute 99th percentile within the specified [4,7] range."""
    if not np.isfinite(abs_q99) or abs_q99 <= 0:
        raise ValueError("Expected a finite positive absolute residual quantile")

    def error(df):
        return (stdtrit(df, 0.995) * np.sqrt(1 - 2 / df) - abs_q99) ** 2

    optimum = minimize_scalar(error, bounds=(4.0, 7.0), method="bounded")
    return float(min((4.0, optimum.x, 7.0), key=error))


@dataclass(frozen=True)
class ParametricLaw:
    market: MarketFit
    df: float
    log_amplitude_sd: float = 0.4

    dgp_id = _DGP_ID
    dgp_version = _DGP_VERSION

    def __post_init__(self):
        if (
            not np.isfinite(self.df)
            or self.df <= 2
            or not np.isfinite(self.log_amplitude_sd)
            or self.log_amplitude_sd <= 0
        ):
            raise ValueError(
                "Require finite-variance Student noise and positive log amplitude SD"
            )

    def parameters(self):
        m = self.market
        return dict(
            target_market_variance=m.target_variance,
            omega=m.omega,
            alpha=m.alpha,
            gamma=m.gamma,
            beta=m.beta,
            high_variance=m.high_variance,
            high_fraction=m.high_fraction,
            high_hazard_multiple=2.0,
            df=self.df,
            log_amplitude_sd=self.log_amplitude_sd,
            outlier_shape="signed-lognormal-single-session",
            empirical_bank_sha256=hashlib.sha256(
                m.bank.astype("<f8", copy=False).tobytes()
            ).hexdigest(),
        )

    def background(self, market_rng, stock_rng, size, market_sd):
        m = self.market
        if not np.isclose(market_sd**2, m.target_variance, rtol=1e-9, atol=0):
            raise ValueError(
                "Market fit and anchor calibration use different market scales"
            )
        ranks = (ndtr(market_rng.standard_normal(size)) * len(m.bank)).astype(int)
        market_z = m.bank[np.minimum(ranks, len(m.bank) - 1)]
        uniforms = np.clip(
            ndtr(stock_rng.standard_normal(size)),
            np.nextafter(0.0, 1.0),
            np.nextafter(1.0, 0.0),
        )
        stock_z = stdtrit(self.df, uniforms) * np.sqrt(1 - 2 / self.df)
        x, h = np.empty(size), np.empty(size)
        variance = m.target_variance
        for i, z in enumerate(market_z):
            h[i] = variance
            x[i] = np.sqrt(variance) * z
            variance = (
                m.omega
                + (m.alpha + m.gamma * (x[i] < 0)) * x[i] ** 2
                + m.beta * variance
            )
        return BackgroundPath(x, stock_z, h)

    def hazard(self, variance, probability):
        q = self.market.high_fraction
        low_multiple = (1 - 2 * q) / (1 - q)
        high = np.asarray(variance) > self.market.high_variance
        return np.minimum(1.0, probability * np.where(high, 2.0, low_multiple))

    def mechanisms(
        self,
        *,
        outlier_probability,
        outlier_scale,
        volatility_probability,
        volatility_duration,
        volatility_multiplier,
        beta_jump_probability,
        beta_jump_sd,
        beta_half_life,
    ):
        return {
            "O": partial(
                self._episode,
                state="O",
                probability=outlier_probability,
                magnitude=outlier_scale,
                duration=1,
            ),
            "V": partial(
                self._episode,
                state="V",
                probability=volatility_probability,
                magnitude=volatility_multiplier,
                duration=volatility_duration,
            ),
            "B": partial(
                self._episode,
                state="B",
                probability=beta_jump_probability,
                magnitude=beta_jump_sd,
                duration=1,
                half_life=beta_half_life,
            ),
        }

    def _episode(
        self,
        inputs: MechanismInputs,
        *,
        state,
        probability,
        magnitude,
        duration,
        half_life=None,
    ) -> MechanismPath:
        if inputs.market_variance is None or inputs.arrival_rng is None:
            raise ValueError(
                "Crisis arrivals need predictable variance and a private arrival stream"
            )
        n = inputs.n_sessions
        base = normal(inputs)
        starts = inputs.arrival_rng.random(n) < self.hazard(
            inputs.market_variance, probability
        )
        if state == "V":
            active = base.residual_multiplier.copy()
            next_free = 0
            for i in np.flatnonzero(starts):
                if i < next_free:
                    starts[i] = False
                else:
                    next_free = i + duration
                    active[i:next_free] = magnitude
            return replace(base, shock_start=starts, residual_multiplier=active)
        if inputs.size_rng is None:
            raise ValueError("O and B require a private size stream")
        if state == "O":
            # E[A^2] equals the squared central amplitude before multiplication by stock scale.
            z = inputs.size_rng.standard_normal((n, 2))
            width = self.log_amplitude_sd
            amplitudes = np.where(z[:, 0] < 0, -1.0, 1.0) * np.exp(
                width * z[:, 1] - width**2
            )
            return replace(
                base,
                shock_start=starts,
                additive_shock=starts * magnitude * inputs.residual_scale * amplitudes,
            )
        signed = inputs.size_rng.choice([-1.0, 1.0], size=n)
        jumps = starts * magnitude * signed
        slopes = inputs.base_beta + lfilter(
            [1.0], [1.0, -(2 ** (-1 / half_life))], jumps
        )
        return replace(base, shock_start=starts, beta_jump=jumps, beta=slopes)
