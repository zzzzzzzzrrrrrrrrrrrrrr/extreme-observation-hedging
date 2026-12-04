"""Training-only daily shock proxies and incremental interventions on frozen Hawkes paths."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def bipower(resid, window=20):
    frame = pd.DataFrame(resid)
    adjacent = frame.abs() * frame.shift().abs()
    return np.sqrt(
        (np.pi / 2) * adjacent.rolling(window, min_periods=window).mean().shift()
    ).to_numpy()


def bp_marks(resid):
    scale = bipower(resid)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = resid / np.where(scale > 0, scale, np.nan)
    good = np.isfinite(z)
    event = good & (np.abs(z) > 4)
    return z, good, event


def fit_o(resid):
    z, good, event = bp_marks(resid)
    t, j = np.where(event[:-1] & np.isfinite(resid[1:]))
    amplitude = z[t, j]
    reversal = -resid[t + 1, j] / resid[t, j]
    partial = (reversal > 0) & (reversal < 1)
    samples = pd.DataFrame(
        dict(
            column=j,
            day=t,
            amplitude=amplitude,
            fraction=reversal,
            subtype=partial.astype(int),
        )
    )
    return samples, good, event


def _roll(values, k):
    return pd.DataFrame(values).rolling(k, min_periods=k).sum().to_numpy()


def _lag(values, k):
    result = np.full_like(values, np.nan)
    result[k:] = values[:-k]
    return result


def ols(x, y, k):
    ok = np.isfinite(y)
    xx = np.where(ok, x[:, None], np.nan)
    sx, sy = _roll(xx, k), _roll(y, k)
    sxx = _roll(xx * xx, k) - sx * sx / k
    sxy = _roll(xx * y, k) - sx * sy / k
    syy = _roll(y * y, k) - sy * sy / k
    b = sxy / np.where(sxx > 1e-14, sxx, np.nan)
    a = (sy - b * sx) / k
    s2 = np.maximum(syy - b * sxy, 0) / (k - 2)
    return a, b, s2, sxx


def separated_events(mask, cooldown):
    for j in range(mask.shape[1]):
        until = 0
        for t in np.flatnonzero(mask[:, j]):
            if t >= until:
                yield t, j
                until = t + cooldown


def decay_fit(target, predictor, mode, bounds):
    """Fit across follow-up days with stock-cluster sandwich uncertainty below."""
    age = np.arange(1, target.shape[1] + 1)

    def individual(p):
        g, h = p[:2]
        fade = np.exp2(-age / h)
        if mode == "variance":
            v = np.exp(p[2]) * (1 + g * predictor * fade)
            term = 0.5 * (np.log(v) + target / v)
        else:
            term = 0.5 * (target - g * predictor * fade) ** 2
        return np.nansum(term, axis=1)

    def objective(p):
        return individual(p).sum() / np.isfinite(target).sum()

    extra = [0.0] if mode == "variance" else []
    opt_bounds = bounds + ([(-3.0, 3.0)] if extra else [])
    fits = [
        minimize(objective, [1.0, h, *extra], method="L-BFGS-B", bounds=opt_bounds)
        for h in [
            bounds[1][0] + 0.2,
            (bounds[1][0] + bounds[1][1]) / 2,
            bounds[1][1] - 0.2,
        ]
    ]
    valid = [s for s in fits if s.success and np.isfinite(s.fun)]
    if not valid:
        raise ValueError("Decay fit failed to converge")
    best = min(valid, key=lambda v: v.fun)
    return best.x, individual


def fit_episodes(x, y, resid):
    _, _, outlier = bp_marks(resid)
    # Freeze the pre-burst scale. Removing detected O days prevents a single tail
    # event from mechanically creating an entire V episode.
    clean = np.where(outlier, np.nan, resid)
    prior = bipower(resid, 60)
    recent = _roll(clean**2, 5) / 5
    den = _lag(prior, 4)
    ratio = recent / np.where(den > 0, den * den, np.nan)
    eligible = np.isfinite(ratio)
    br = ols(x, y, 63)
    records = []
    diagnostics = {}
    for kind, k, half_bounds in [
        ("V", 5, (0.5, 120)),
        ("short", 5, (0.5, 10)),
        ("persistent", 20, (20, 60)),
    ]:
        if kind == "V":
            ok = eligible
            trigger = ok & (ratio >= 2)
            cooldown = 40
        else:
            a, b, s2, sxx = ols(x, y, k)
            old_a, old_b, old_v, old_xx = (_lag(v, k) for v in br)
            change = b - old_b
            error = np.sqrt(old_v * (1 / sxx + 1 / old_xx))
            stat = change / np.where(error > 0, error, np.nan)
            ok = np.isfinite(stat)
            trigger = ok & (abs(stat) >= 2.58)
            cooldown = 60
        target = []
        lead = []
        events = []
        for t, j in separated_events(trigger, cooldown):
            if t + 60 >= len(x):
                continue
            sl = slice(t + 1, t + 61)
            if kind == "V":
                yy = clean[sl, j] ** 2 / den[t, j] ** 2
                amp = ratio[t, j] - 1
                pp = np.full(60, amp)
            else:
                scale = np.sqrt(old_v[t, j])
                yy = (y[sl, j] - old_a[t, j] - old_b[t, j] * x[sl]) / scale
                pp = change[t, j] * x[sl] / scale
                # Robustly bound the influence of isolated abnormal follow-up returns.
                yy = np.where(outlier[sl, j], np.nan, yy)
                amp = change[t, j]
            if np.isfinite(yy).sum() < 20:
                continue
            target.append(yy)
            lead.append(pp)
            events.append((j, t, amp))
        target, lead = np.array(target), np.array(lead)
        params, loss = decay_fit(
            target, lead, "variance" if kind == "V" else "slope", [(0, 10), half_bounds]
        )
        from scipy.optimize._numdiff import approx_derivative
        from scipy.linalg import pinvh

        score = approx_derivative(loss, params)
        H = approx_derivative(lambda q: approx_derivative(loss, q).sum(axis=0), params)
        clusters = pd.DataFrame(score).groupby([a[0] for a in events]).sum().to_numpy()
        inv = pinvh((H + H.T) / 2)
        se = np.sqrt(np.maximum(np.diag(inv @ (clusters.T @ clusters) @ inv), 0))
        boundary = bool(
            np.isclose(params[0], 0, atol=1e-4)
            or min(abs(params[1] - np.array(half_bounds))) < 0.01
        )
        diag = dict(
            gain=float(params[0]),
            half=float(params[1]),
            se_gain=float(se[0]),
            se_half=float(se[1]),
            bound=boundary,
            n=len(events),
            eligible=int(ok[:-60].sum()),
            rate=len(events) / int(ok[:-60].sum()),
        )
        if kind == "V":
            diag["followup_variance_level"] = float(np.exp(params[2]))
        diagnostics[kind] = diag
        records.extend(
            dict(kind=kind, column=j, day=t, raw=amp, amplitude=amp * params[0])
            for j, t, amp in events
        )
    return pd.DataFrame(records), diagnostics


class EmpiricalMarks:
    def __init__(self, o, episodes, params):
        self.o = o
        self.episodes = episodes
        self.params = params

    def draw(self, kind, size, rng):
        u = rng.random((size, 4))
        return self.quantiles(kind, u)

    def quantiles(self, kind, u):
        if kind == "O":
            reversal = u[:, 0] < self.o.subtype.mean()
            amp = np.empty(len(u))
            frac = np.zeros(len(u))
            for sub in (0, 1):
                ix = reversal == sub
                if not ix.any():
                    continue
                data = self.o.loc[self.o.subtype.eq(sub)]
                pos = np.sort(data.loc[data.amplitude > 0, "amplitude"].to_numpy())
                neg = np.sort(-data.loc[data.amplitude < 0, "amplitude"].to_numpy())
                p = neg.mean() / (neg.mean() + pos.mean())
                sign = u[ix, 1] < p

                def at(a, q):
                    return a[np.minimum((q * len(a)).astype(int), len(a) - 1)]

                amp[ix] = np.where(sign, at(pos, u[ix, 2]), -at(neg, u[ix, 2]))
                if sub:
                    frac[ix] = at(np.sort(data.fraction.to_numpy()), u[ix, 3])
            return amp, frac, reversal
        keys = ["V"] if kind == "V" else ["short", "persistent"]
        ratio = self.params["short"]["rate"] / (
            self.params["short"]["rate"] + self.params["persistent"]["rate"]
        )
        idx = np.zeros(len(u), int) if kind == "V" else (u[:, 0] >= ratio).astype(int)
        amp = np.empty(len(idx))
        half = np.empty(len(idx))
        for i, key in enumerate(keys):
            a = np.sort(
                self.episodes.loc[self.episodes.kind == key, "amplitude"].to_numpy()
            )
            mask = idx == i
            amp[mask] = a[np.minimum((len(a) * u[mask, 1]).astype(int), len(a) - 1)]
            half[mask] = self.params[key]["half"]
        return amp, half, idx


def event_scale(x, y):
    """Observable pre-event local daily bipower scale, with an intercept and market slope."""
    if len(y) < 22:
        return np.nan
    X = np.column_stack([np.ones(len(x)), x])
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return np.sqrt(np.pi / 2 * np.mean(abs(e[-21:-1] * e[-20:])))


def inject_mixture(x, eps, beta, jump, marks, o_rate, rng):
    """One competing onset per day; ongoing decays may overlap, including later onsets."""
    n = len(x)
    y = beta * x + eps
    attempted = np.zeros((n, 3), int)
    onsets = np.zeros_like(attempted)
    additive = np.zeros(n)
    variance = np.zeros(n)
    shift = np.zeros(n)
    rates = np.array(
        [
            o_rate,
            marks.params["V"]["rate"],
            sum(marks.params[k]["rate"] for k in ("short", "persistent")),
        ]
    )
    if rates.sum() > 1:
        raise ValueError("Competing daily rates exceed one")
    cutoff = rates.cumsum()
    wait = 0.0
    blocked_reverse = 0
    for t in range(32, n):
        if wait:
            if jump[t]:
                blocked_reverse += 1
            else:
                additive[t] += wait
            wait = 0.0
        kind = np.searchsorted(cutoff, rng.random())
        if kind < 3:
            attempted[t, kind] = 1
            if kind != 0 or not jump[t]:
                onsets[t, kind] = 1
                label = ("O", "V", "B")[kind]
                amp, tail, _ = marks.draw(label, 1, rng)
                amp, tail = amp.item(), tail.item()
                if label == "O":
                    local = event_scale(x[max(0, t - 63) : t], y[max(0, t - 63) : t])
                    additive[t] += local * amp
                    wait = -local * amp * tail
                else:
                    arr = variance if label == "V" else shift
                    arr[t:] += amp * np.exp2(-np.arange(n - t) / tail)
        y[t] = (
            beta * x[t]
            + shift[t] * x[t]
            + np.sqrt(1 + variance[t]) * eps[t]
            + additive[t]
        )
    if np.any(jump & (additive != 0)):
        raise AssertionError("O collision")
    np.testing.assert_allclose(
        y - (beta * x + eps),
        shift * x + (np.sqrt(1 + variance) - 1) * eps + additive,
        rtol=0,
        atol=1e-12,
    )
    return y, dict(
        attempts=attempted,
        onsets=onsets,
        blocked_reverse=blocked_reverse,
        occupied=np.column_stack([additive != 0, variance > 0.01, abs(shift) > 0.01]),
        additive=additive,
    )
