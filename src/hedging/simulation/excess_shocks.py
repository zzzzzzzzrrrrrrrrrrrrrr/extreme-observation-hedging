"""Incremental variance shocks on a frozen, market-conditional stock background."""

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import t as student

from .mechanisms import MechanismPath


def stock_return(y, rf=0.0, inverse=False):
    """C1, monotone tail map on total returns, identity down to -95%."""
    y = np.asarray(y, float)
    total = y + rf
    mask = total < -0.95
    tail = total[mask]
    if inverse and np.any(tail <= -1):
        raise ValueError("Return outside the observation map's support")
    out = y.copy()
    if inverse:
        out[mask] = -0.95 - 0.05 * (0.05 / (1 + tail) - 1) - rf
    else:
        out[mask] = -1 + 0.05 / (1 + (-0.95 - tail) / 0.05) - rf
        if np.any(out[mask] + rf <= -1):
            raise FloatingPointError("Physical floor lost to numerical saturation")
    return out


def conditional_variance(residual, scale, spill, market_z, gas, law):
    """Variance conditional on market design, observed past and fitted stock scale."""
    e = np.asarray(residual, float)
    scale = np.asarray(scale)
    df, s = law.body
    cut = law.cutoff
    body_second = 2 * quad(lambda z: z * z * student.pdf(z / s, df) / s, 0, cut)[0]
    body_second /= 2 * student.cdf(cut / s, df) - 1
    z_m = np.clip(market_z, -4, 4)
    pp = expit(law.mark_sign[0] + law.mark_sign[1] * z_m + law.mark_sign[2] * spill)
    mean = np.zeros(len(e))
    second = np.zeros(len(e))
    for sign, p, params in [
        (1, pp, law.positive_tail),
        (-1, 1 - pp, law.negative_tail),
    ]:
        xi, b, level, direction = params
        if xi >= 0.5:
            raise ValueError("Fitted tail has no finite second moment")
        b = b * np.exp(level * spill + direction * z_m)
        mean += sign * p * (cut + b / (1 - xi))
        second += p * (
            cut**2 + 2 * cut * b / (1 - xi) + 2 * b * b / ((1 - xi) * (1 - 2 * xi))
        )
    base, own, cross, decay, contemp, env = law.stock_clock
    dm = law.market_clock[2]
    f = np.full(e.shape[1], gas.location)
    hs = np.zeros_like(f)
    hm = 0.0
    variance = np.empty_like(e)
    for t, row in enumerate(e):
        market_jump = market_z[t] <= law.market_cut
        p = -np.expm1(
            -(
                base * np.exp(env * spill[t])
                + own * hs
                + cross * hm
                + contemp * market_jump
            )
        )
        sig = scale * np.exp(f)
        variance[t] = sig**2 * (
            (1 - p) * body_second + p * second[t] - (p * mean[t]) ** 2
        )
        valid = np.isfinite(row)
        z = np.where(valid, row / sig, 0.0)
        jump = abs(z + p * mean[t]) > cut
        f = gas.advance(f, np.where(valid & ~jump, gas.score(z), 0.0), spill[t])
        hs = decay * hs + (1 - decay) * np.where(valid, jump, p)
        hm = dm * hm + (1 - dm) * market_jump
    if not (np.isfinite(variance) & (variance > 0)).all():
        raise ArithmeticError("Nonpositive or missing background variance")
    return variance


def fit_increment(real, backgrounds):
    """Fit the excess response after subtracting N's triggered profile."""
    series = [real, *backgrounds]
    bounded = [np.minimum(q, 9.0) for q in series]
    stats = [pd.DataFrame(q).rolling(5).mean().to_numpy() for q in bounded]
    valid = np.logical_and.reduce([np.isfinite(a) for a in stats])
    cut = float(np.quantile(np.concatenate([a[valid] for a in stats[1:]]), 0.95))
    profiles, events = [], []
    for q, stat in zip(bounded, stats, strict=True):
        hit = (stat > cut) & valid
        rising = hit & ~np.vstack([np.zeros_like(hit[:1]), hit[:-1]])
        last = np.full(q.shape[1], -21)
        idx, rows = [], []
        for t, flags in enumerate(rising):
            names = np.flatnonzero(flags & (t - last >= 20))
            last[names] = t
            idx.extend((t, j, stat[t, j] - cut) for j in names)
            if t + 20 < len(q):
                rows.extend(q[t + 1 : t + 21, names].T)
        profiles.append(np.nanmean(np.asarray(rows), axis=0))
        events.append(idx)
    h = np.arange(1, 21)
    excess = profiles[0] - np.mean(profiles[1:], axis=0)

    def estimate(half):
        decay = np.exp2(-h / half)
        gain = max(float(excess @ decay / (decay @ decay)), 0.0)
        return np.sum((excess - gain * decay) ** 2), gain

    opt = minimize_scalar(
        lambda half: estimate(half)[0], bounds=(1, 20), method="bounded"
    )
    half = min((1.0, opt.x, 20.0), key=lambda v: estimate(v)[0])
    gain = estimate(half)[1]
    marks = pd.DataFrame(events[0], columns=["day", "column", "raw"])
    marks["amplitude"] = gain * marks.raw / marks.raw.mean()
    marks["kind"] = "V"
    rates = np.array([len(v) / valid.sum() for v in events])
    info = dict(
        rate=max(0.0, rates[0] - rates[1:].mean()),
        real_rate=rates[0],
        background_rate=rates[1:].mean(),
        gain=gain,
        half=half,
        bound=bool(half <= 1.001 or half >= 19.999),
        cutoff=cut,
        stocks=real.shape[1],
        matched_days=int(valid.sum()),
        counts=list(map(len, events)),
    )
    profile = pd.DataFrame(
        dict(
            lag=h,
            real=profiles[0],
            background=np.mean(profiles[1:], axis=0),
            excess=excess,
            fitted=gain * np.exp2(-h / half),
        )
    )
    return marks, info, profile


def add_variance_pulse(variance, start, amplitude, half):
    if amplitude < 0 or half <= 0:
        raise ValueError("Invalid variance pulse")
    tail = variance[start:]
    np.maximum(tail, amplitude * np.exp2(-np.arange(len(tail)) / half), out=tail)


def mixed_path(x, eps, beta, jump, marks, o_rate, rng, event_scale, rf):
    n = len(x)
    rates = np.cumsum(
        [
            o_rate,
            marks.params["V"]["rate"],
            sum(marks.params[k]["rate"] for k in ("short", "persistent")),
        ]
    )
    if rates[-1] > 1:
        raise ValueError("Competing probabilities exceed one")
    add, variance, shift = np.zeros((3, n))
    attempts = np.zeros((n, 3), int)
    onsets = np.zeros_like(attempts)
    y = stock_return(beta * x + eps, rf)
    wait, blocked = 0.0, 0
    for t in range(32, n):
        if wait:
            if jump[t]:
                blocked += 1
            else:
                add[t] += wait
            wait = 0.0
        k = np.searchsorted(rates, rng.random())
        if k < 3:
            attempts[t, k] = 1
            if k or not jump[t]:
                onsets[t, k] = 1
                a, tail, _ = marks.draw("OVB"[k], 1, rng)
                a, half = a.item(), tail.item()
                if k == 0:
                    sl = slice(max(t - 63, 0), t)
                    impulse = event_scale(x[sl], y[sl]) * a
                    add[t] += impulse
                    wait = -impulse * half
                elif k == 1:
                    add_variance_pulse(variance, t, a, half)
                else:
                    shift[t:] += a * np.exp2(-np.arange(n - t) / half)
        y[t] = stock_return(
            (beta + shift[t]) * x[t] + np.sqrt(1 + variance[t]) * eps[t] + add[t], rf
        )
    path = MechanismPath(
        beta + shift, onsets.any(axis=1), add, np.sqrt(1 + variance), shift
    )
    raw = path.beta * x + path.residual_multiplier * eps + path.additive_shock
    np.testing.assert_allclose(y, stock_return(raw, rf), rtol=0, atol=1e-12)
    assert not np.any(jump & (add != 0))
    return y, dict(
        path=path,
        attempts=attempts,
        onsets=onsets,
        blocked_reverse=blocked,
        occupied=np.column_stack([add != 0, variance > 0.01, abs(shift) > 0.01]),
        additive=add,
        guard=int((raw + rf < -0.95).sum()),
        raw_min=(raw + rf).min(),
    )
