"""Fixed-design distribution diagnostics with exact weighted 1D transport."""

import numpy as np


def risk_moments(frame, crash):
    """The input retains every scheduled session; missing stock returns break lag pairs."""
    u = frame.u.to_numpy()
    prev = frame.groupby("family", sort=False).u.shift().to_numpy()
    valid = np.isfinite(u) & np.isfinite(prev)
    a, b = prev[valid], u[valid]
    ok = np.isfinite(u)
    x = frame.x.to_numpy()[ok]
    u = u[ok]
    bad = x <= crash
    if bad.sum() < 3 or not (np.abs(a) > 3).any():
        raise ValueError("Insufficient conditional risk observations")
    v = u[bad]
    return dict(
        abs_u_lag1=np.corrcoef(abs(a), abs(b))[0, 1],
        squared_u_lag1=np.corrcoef(a * a, b * b)[0, 1],
        next_event_given_event=np.mean(abs(b[abs(a) > 3]) > 3),
        abs_u_p99=np.quantile(abs(u), 0.99),
        left_es01=-u[u <= np.quantile(u, 0.01)].mean(),
        extreme_rate=np.mean(abs(u) > 3),
        crash_lower_mean=v[v <= np.quantile(v, 0.05)].mean(),
        crash_corr=np.corrcoef(x[bad], v)[0, 1],
    )


class ProjectionDistance:
    """Cache pooled order statistics. Bootstrap multiplicities apply to whole stocks."""

    def __init__(self, history, simulation, ih, isim, lo=0.0, hi=1.0):
        order = np.argsort(np.r_[history, simulation], kind="stable")
        self.dx = np.diff(np.r_[history, simulation][order])
        self.group = np.r_[ih, isim][order]
        self.empirical = order < len(history)
        self.lo, self.hi = lo, hi

    def __call__(self, weights):
        w = weights[self.group]
        a = np.cumsum(w * self.empirical)
        b = np.cumsum(w * ~self.empirical)
        if a[-1] == 0 or b[-1] == 0:
            raise ValueError("Empty weighted risk population")
        fa, fb = a[:-1] / a[-1], b[:-1] / b[-1]
        if self.lo or self.hi != 1:
            fa = np.clip(fa, self.lo, self.hi)
            fb = np.clip(fb, self.lo, self.hi)
        return np.sum(abs(fa - fb) * self.dx) / (self.hi - self.lo)


def risk_projections(frame, stress, market_sd, directions):
    u = frame.u.to_numpy()
    x = frame.x.to_numpy()
    g = frame.cluster.to_numpy()
    ok = np.isfinite(u)
    loss = frame.loss.to_numpy()
    valid_loss = np.isfinite(loss) & ok
    out = {
        "u_lower02": [(u[ok], g[ok], 0, 0.02)],
        "u_upper02": [(u[ok], g[ok], 0.98, 1)],
        "hedge_loss_upper02": [(loss[valid_loss], g[valid_loss], 0.98, 1)],
    }
    stress_rows = ok & (abs(x) > stress)
    joint = np.column_stack([x[stress_rows] / market_sd, u[stress_rows]])
    out["joint_swd"] = [(joint @ d, g[stress_rows], 0, 1) for d in directions[2]]
    for length in (5, 20):
        chunks, keys = [], []
        for _, path in frame.groupby("family", sort=False):
            assert np.all(np.diff(path.session.to_numpy()) == 1)
            us = path.u.to_numpy()
            if len(us) < length:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(abs(us), length)
            windows = windows[np.isfinite(windows).all(axis=1)]
            chunks.append(windows)
            keys.append(np.full(len(windows), path.cluster.iloc[0]))
        mat = np.concatenate(chunks)
        ids = np.concatenate(keys)
        out[f"path{length}_swd"] = [(mat @ d, ids, 0, 1) for d in directions[length]]
    return out


def distances(empirical, simulated):
    calculations = {}
    for metric, real in empirical.items():
        calculations[metric] = [
            ProjectionDistance(a, b, ka, kb, lo, hi)
            for (a, ka, lo, hi), (b, kb, _, _) in zip(
                real, simulated[metric], strict=True
            )
        ]
    return calculations


def transport_score(calc, weights):
    return {
        metric: np.mean([f(weights) for f in group]) for metric, group in calc.items()
    }


def sphere_directions(seed, count):
    rng = np.random.default_rng(seed)
    out = {}
    for n in (2, 5, 20):
        v = rng.normal(size=(count, n))
        out[n] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out
