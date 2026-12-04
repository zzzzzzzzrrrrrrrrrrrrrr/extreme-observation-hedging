"""Stock backgrounds conditional on an externally supplied, dated market design."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import digamma, expit, gammaln, stdtr, stdtrit
from scipy.stats import genpareto

from .innovations import BackgroundPath


def _fit(fun, starts, bounds, *, jac=False):
    """Bounded multistart likelihood. Retain optimizer and active-bound evidence."""
    attempts = []
    for start in starts:
        res = minimize(
            fun,
            start,
            jac=jac,
            bounds=bounds,
            method="L-BFGS-B",
            options={"maxiter": 350, "ftol": 3e-11, "gtol": 3e-6, "maxls": 40},
        )
        gradient = np.array(res.jac, copy=True)
        for j, (lo, hi) in enumerate(bounds):
            if (
                res.x[j] <= lo + 1e-7
                and gradient[j] > 0
                or res.x[j] >= hi - 1e-7
                and gradient[j] < 0
            ):
                gradient[j] = 0
        attempts.append(
            dict(
                success=bool(res.success),
                loss=float(res.fun),
                iterations=int(res.nit),
                message=str(res.message),
                projected_gradient=float(abs(gradient).max()),
                params=res.x.tolist(),
            )
        )
    valid = [
        a
        for a in attempts
        if a["success"] and np.isfinite(a["loss"]) and a["projected_gradient"] < 0.002
    ]
    if not valid:
        raise ArithmeticError(f"No converged likelihood fit: {attempts}")
    best = min(valid, key=lambda a: a["loss"])
    return np.array(best["params"]), attempts


def market_state(x, prior_sd, history=None):
    """Trailing 20 squared market moves, strictly before the current observation."""
    x = np.asarray(x, float)
    preceding = np.asarray([] if history is None else history, float)[-20:]
    if (
        x.ndim != 1
        or not np.isfinite(x).all()
        or not np.isfinite(preceding).all()
        or prior_sd <= 0
    ):
        raise ValueError("Invalid market design")
    sq = np.r_[np.full(20 - len(preceding), prior_sd**2), preceding**2, x**2]
    variance = np.convolve(sq, np.ones(20) / 20, mode="valid")[:-1]
    sd = np.sqrt(np.maximum(variance, prior_sd**2 * 1e-6))
    return np.clip(np.log(sd / prior_sd), -3, 3), x / sd, sd**2


@dataclass(frozen=True)
class ScoreVol:
    location: float
    persistence: float
    feedback: float
    spill: float
    df: float

    def score(self, z):
        q = np.square(z)
        return (self.df + 1) * q / (self.df - 2 + q) - 1

    def advance(self, f, score, spill):
        return (
            self.location
            + self.persistence * (f - self.location)
            + self.feedback * score
            + self.spill * spill
        )

    def filtered(self, y, spill, missing=None, cutoff=None):
        y = np.asarray(y, float)
        f = np.full(y.shape[1], self.location)
        z = np.empty_like(y)
        for t, row in enumerate(y):
            z[t] = row * np.exp(-f)
            valid = np.isfinite(row)
            if missing is not None:
                valid &= ~missing[t]
            if cutoff is not None:
                valid &= np.abs(z[t]) <= cutoff
            f = self.advance(f, np.where(valid, self.score(z[t]), 0.0), spill[t])
        return z

    @classmethod
    def fit(cls, y, spill, jump_mask=None):
        y = np.asarray(y, float)
        mask = np.isfinite(y)
        update = mask if jump_mask is None else mask & ~jump_mask
        n = mask.sum()
        if n < 100 or not np.isfinite(spill).all():
            raise ValueError("Insufficient finite training data")
        vals = np.where(mask, y, 0.0)

        def objective(p):
            mu, phi, k, eta, nu = p
            f = np.full(vals.shape[1], mu)
            grad = np.zeros((5, len(f)))
            grad[0] = 1.0
            loss = 0.0
            deriv = np.zeros(5)
            for t, row in enumerate(vals):
                ok = mask[t]
                q = row**2 * np.exp(-2 * f)
                r = q / (nu - 2 + q)
                log = np.log1p(q / (nu - 2))
                s = ((nu + 1) * r - 1) * ok
                loss += np.sum((f + (nu + 1) * 0.5 * log) * ok)
                deriv -= grad @ s
                deriv[4] += 0.5 * np.sum((log - (nu + 1) * r / (nu - 2)) * ok)
                grad *= phi - 2 * k * (nu + 1) * r * (1 - r) * update[t]
                grad[0] += 1 - phi
                grad[1] += f - mu
                s = s * update[t]
                grad[2] += s
                grad[3] += spill[t]
                grad[4] += k * (r - (nu + 1) * r * (1 - r) / (nu - 2)) * update[t]
                f = mu + phi * (f - mu) + k * s + eta * spill[t]
            loss = (
                loss / n
                + 0.5 * np.log((nu - 2) * np.pi)
                + gammaln(nu / 2)
                - gammaln((nu + 1) / 2)
            )
            deriv /= n
            deriv[4] += 0.5 * (1 / (nu - 2) + digamma(nu / 2) - digamma((nu + 1) / 2))
            return loss, deriv

        p, log = _fit(
            objective,
            [[-0.2, 0.9, 0.07, 0.02, 5.0], [-0.05, 0.97, 0.10, 0.005, 7.0]],
            [(-2, 1), (0.1, 0.995), (0.0001, 0.20), (-0.25, 0.25), (2.15, 12.0)],
            jac=True,
        )
        model = cls(*p)
        # Bounded forcing ensures stationary log scale for a stationary driver.
        # Uniform contraction also ensures forgetting of the initial filter.
        if max(abs(p[1]), abs(p[1] - p[2] * (p[4] + 1) / 2)) >= 1:
            raise ArithmeticError("Score filter failed the contraction check")
        return model, log


class ConditionalFHS:
    """Sample valid same-name blocks in conditional PIT space, then restore current-market marginals."""

    def __init__(self, z, m, spill):
        self.cuts = np.quantile(m, [0.05, 0.25, 0.75, 0.95])
        self.regime_cut = float(np.median(spill))
        strata = np.searchsorted(self.cuts, m) + 5 * (spill > self.regime_cut)
        self.values = []
        self.pits = np.full_like(z, np.nan)
        for j in range(10):
            rows = strata == j
            vals = np.sort(z[rows][np.isfinite(z[rows])])
            if len(vals) < 50:
                raise ValueError("Missing training pressure stratum")
            self.values.append(vals - vals.mean())
            self.pits[rows] = (np.searchsorted(vals, z[rows], side="left") + 0.5) / len(
                vals
            )
        self.pits[~np.isfinite(z)] = np.nan
        self.donors = {}
        for length in range(2, 6):
            valid = np.isfinite(
                np.lib.stride_tricks.sliding_window_view(self.pits, length, axis=0)
            ).all(axis=-1)
            for j in range(10):
                ij = np.argwhere(valid & (strata[: len(valid), None] == j))
                if len(ij) == 0:
                    raise ValueError("No continuous same-stock donor blocks")
                self.donors[length, j] = ij

    def draw(self, rng, m, spill):
        bins = np.searchsorted(self.cuts, m) + 5 * (spill > self.regime_cut)
        z = np.empty(len(m))
        t = 0
        while t < len(m):
            k = int(rng.integers(2, 6))
            donors = self.donors[k, bins[t]]
            day, stock = donors[rng.integers(len(donors))]
            for off in range(min(k, len(m) - t)):
                vals = self.values[bins[t + off]]
                rank = self.pits[day + off, stock]
                index = np.clip(rank * len(vals) - 0.5, 0, len(vals) - 1)
                lo = int(index)
                z[t + off] = vals[lo] + (index - lo) * (
                    vals[min(lo + 1, len(vals) - 1)] - vals[lo]
                )
            t += k
        return z


def _trace(events, decay):
    return np.concatenate(
        (
            np.zeros_like(events[:1]),
            lfilter([1 - decay], [1.0, -decay], events[:-1], axis=0),
        ),
        axis=0,
    )


@dataclass(frozen=True)
class JumpLaw:
    market_cut: float
    cutoff: float
    market_clock: tuple
    stock_clock: tuple
    mark_sign: tuple
    positive_tail: tuple
    negative_tail: tuple
    body: tuple

    @classmethod
    def fit(cls, z, m, spill, cutoff):
        mcut = float(np.quantile(m, 0.05))
        m_event = (m <= mcut).astype(float)
        observed = np.isfinite(z)
        event = (abs(z) > cutoff) & observed
        logs = {}

        def bern(lam, e):
            return np.where(e, -np.log(-np.expm1(-lam)), lam)

        def m_nll(p):
            return bern(p[0] + p[1] * _trace(m_event, p[2]), m_event).mean()

        mp, logs["market_clock"] = _fit(
            m_nll,
            [[0.03, 0.25, 0.65], [0.04, 0.1, 0.9]],
            [(0.0001, 0.75), (0, 0.98), (0.01, 0.99)],
        )
        mh = _trace(m_event, mp[2])

        # Missing days have unavailable stock marks, not recorded non-events.
        # Conditional mean intensity advances the missing stock event history.
        def stock_terms(p):
            base, own, cross, decay, contemp, env = p
            h = np.zeros(z.shape[1])
            loss = 0.0
            for t, e in enumerate(event):
                intensity = (
                    base * np.exp(env * spill[t])
                    + own * h
                    + cross * mh[t]
                    + contemp * m_event[t]
                )
                prob = -np.expm1(-intensity)
                loss += np.sum(bern(intensity, e) * observed[t])
                h = decay * h + (1 - decay) * np.where(observed[t], e, prob)
            return loss / observed.sum()

        sp, logs["stock_clock"] = _fit(
            stock_terms,
            [[0.03, 0.2, 0.08, 0.60, 0.02, 0.0], [0.04, 0.1, 0.10, 0.90, 0.01, 0.1]],
            [(0.0001, 0.75), (0, 0.98), (0, 3), (0.01, 0.99), (0, 1), (-2, 2)],
        )
        market_marks = np.broadcast_to(np.clip(m, -4, 4)[:, None], z.shape)[event]
        level_marks = np.broadcast_to(spill[:, None], z.shape)[event]
        pos = z[event] > 0

        def sign_nll(p):
            eta = p[0] + p[1] * market_marks + p[2] * level_marks
            return (np.logaddexp(0, eta) - pos * eta).mean()

        sign, logs["sign"] = _fit(
            sign_nll, [[0, 0, 0], [0.05, 0.1, 0.1]], [(-4, 4), (-2, 2), (-2, 2)]
        )
        tails = []
        for label, v in [
            ("positive", z[event & (z > 0)]),
            ("negative", -z[event & (z < 0)]),
        ]:
            excess = v - cutoff
            sign_mask = pos if label == "positive" else ~pos
            lvl, direction = level_marks[sign_mask], market_marks[sign_mask]

            def tail_nll(p):
                return -genpareto.logpdf(
                    excess, p[0], scale=np.exp(p[1] + p[2] * lvl + p[3] * direction)
                ).mean()

            p, logs[label] = _fit(
                tail_nll,
                [
                    [0.1, np.log(excess.mean()), 0.0, 0.0],
                    [0.25, np.log(excess.mean()), 0.1, -0.1],
                ],
                [(0, 0.47), (-5, 4), (-1.0, 1.0), (-0.5, 0.5)],
            )
            tails.append((p[0], np.exp(p[1]), p[2], p[3]))
        bulk = z[observed & ~event]

        def truncated(p):
            df, scale = p
            a = cutoff / scale
            return (
                0.5 * np.log(df * np.pi)
                + np.log(scale)
                + gammaln(df / 2)
                - gammaln((df + 1) / 2)
                + 0.5 * (df + 1) * np.log1p((bulk / scale) ** 2 / df).mean()
                + np.log(2 * stdtr(df, a) - 1)
            )

        body, logs["body"] = _fit(truncated, [[5, 0.7], [8, 1]], [(2.1, 50), (0.05, 5)])
        return cls(
            mcut, cutoff, tuple(mp), tuple(sp), tuple(sign), *tails, tuple(body)
        ), logs

    @property
    def branching_radius(self):
        return max(self.market_clock[1], self.stock_clock[1])

    def draw(self, rng, m, spill):
        n = len(m)
        gates, signs, sizes = rng.random((n, 3)).T
        base, own, cross, decay, contemp, env = self.stock_clock
        h_market = h_stock = 0.0
        md = self.market_clock[2]
        is_market = m <= self.market_cut
        prob_pos = expit(
            self.mark_sign[0]
            + self.mark_sign[1] * np.clip(m, -4, 4)
            + self.mark_sign[2] * spill
        )
        df, scale = self.body
        bound = stdtr(df, self.cutoff / scale)
        core = scale * stdtrit(df, 1 - bound + sizes * (2 * bound - 1))

        def jumps(p):
            xi, b, level, direct = p
            return self.cutoff + genpareto.ppf(
                sizes, xi, scale=b * np.exp(level * spill + direct * np.clip(m, -4, 4))
            )

        positive, negative = jumps(self.positive_tail), jumps(self.negative_tail)

        def mean_size(p):
            return self.cutoff + p[1] * np.exp(
                p[2] * spill + p[3] * np.clip(m, -4, 4)
            ) / (1 - p[0])

        mark_mean = prob_pos * mean_size(self.positive_tail) - (
            1 - prob_pos
        ) * mean_size(self.negative_tail)
        z = core.copy()
        jump = np.empty(n, bool)
        for t in range(n):
            hazard = (
                base * np.exp(env * spill[t])
                + own * h_stock
                + cross * h_market
                + contemp * is_market[t]
            )
            prob = -np.expm1(-hazard)
            jump[t] = gates[t] < prob
            if jump[t]:
                z[t] = positive[t] if signs[t] < prob_pos[t] else -negative[t]
            z[t] -= prob * mark_mean[t]
            h_stock = decay * h_stock + (1 - decay) * jump[t]
            h_market = md * h_market + (1 - md) * is_market[t]
        return z, jump


@dataclass(frozen=True)
class FixedDesignBackground:
    x: np.ndarray
    spill: np.ndarray
    market_z: np.ndarray
    prior_variance: np.ndarray
    volatility: ScoreVol
    innovation: ConditionalFHS | JumpLaw

    def __call__(self, market_rng, stock_rng, size, market_sd):
        if not (
            len(self.x)
            == len(self.spill)
            == len(self.market_z)
            == len(self.prior_variance)
            == size
        ):
            raise ValueError("Market design does not match the simulated clock")
        if isinstance(self.innovation, JumpLaw):
            z, jump = self.innovation.draw(stock_rng, self.market_z, self.spill)
        else:
            z = self.innovation.draw(stock_rng, self.market_z, self.spill)
            jump = np.zeros(size, bool)
        f = self.volatility.location
        eps = np.empty(size)
        for t in range(size):
            eps[t] = np.exp(f) * z[t]
            # A route-B background tail mark has its own excitation channel.
            score = 0.0 if jump[t] else self.volatility.score(z[t])
            f = self.volatility.advance(f, score, self.spill[t])
        return BackgroundPath(self.x.copy(), eps, self.prior_variance.copy())
