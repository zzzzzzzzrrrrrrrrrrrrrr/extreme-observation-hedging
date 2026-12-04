"""Observable prefix features and observable-path likelihood for dated interventions."""

import numpy as np
from scipy.special import expit, gammaln, logsumexp, stdtr


def features(y, x, pre, h):
    """One row, one path. Only returns through the scoring close enter."""
    y = np.asarray(y)[: pre + h + 1]
    x = np.asarray(x)[: len(y)]
    old_x = x[:pre]
    old_y = y[:pre]
    X = np.column_stack([np.ones(pre), old_x])
    intercept, beta = np.linalg.lstsq(X, old_y, rcond=None)[0]
    residual = y - intercept - beta * x
    scale = max(np.sqrt(np.mean(residual[:pre] ** 2)), 1e-8)
    market_scale = max(np.sqrt(np.mean(old_x**2)), 1e-8)
    u = residual / scale
    m = x / market_scale
    ue = u[pre:]
    me = m[pre:]
    product = np.sum(ue * me)
    energy = me @ me
    # Event slope with pre-event intercept fixed and a one-observation ridge.
    slope = product / (1 + energy) * scale / market_scale
    score = product / np.sqrt(max(energy, 1e-12))
    rev = -ue[0] * ue[1] if h else 0.0
    recent = u[-5:]
    return [
        abs(me[-1]),
        ue[-1],
        abs(ue[-1]),
        ue[-1] * me[-1],
        product,
        abs(product),
        slope,
        abs(slope),
        score,
        abs(score),
        np.sqrt(np.mean(ue**2)),
        np.sqrt(np.mean(recent**2)),
        rev,
        float(h > 0),
        np.max(abs(ue)),
    ]


class HawkesDensity:
    """Filter exact centered stock innovations, including their location compensator."""

    def __init__(self, gas, jumps, m, spill):
        self.gas = gas
        self.j = jumps
        self.df, self.body_scale = jumps.body
        self.log_body = (
            gammaln((self.df + 1) / 2)
            - gammaln(self.df / 2)
            - 0.5 * np.log(np.pi * self.df)
            - np.log(
                self.body_scale
                * (2 * stdtr(self.df, jumps.cutoff / self.body_scale) - 1)
            )
        )
        self.market = m <= jumps.market_cut
        self.pp = expit(
            jumps.mark_sign[0]
            + jumps.mark_sign[1] * np.clip(m, -4, 4)
            + jumps.mark_sign[2] * spill
        )
        self.spill = spill
        self.sp = []
        self.shape = []
        for xi, b, level, direct in (jumps.positive_tail, jumps.negative_tail):
            self.sp.append(b * np.exp(level * spill + direct * np.clip(m, -4, 4)))
            self.shape.append(xi)
        self.mean = self.pp * (jumps.cutoff + self.sp[0] / (1 - self.shape[0])) - (
            1 - self.pp
        ) * (jumps.cutoff + self.sp[1] / (1 - self.shape[1]))
        base, own, cross, decay, contemp, env = jumps.stock_clock
        hm = 0.0
        self.hazard = []
        for s, k in zip(spill, self.market, strict=True):
            self.hazard.append(base * np.exp(env * s) + cross * hm + contemp * k)
            hm = jumps.market_clock[2] * hm + (1 - jumps.market_clock[2]) * k
        self.own = own
        self.decay = decay

    def step(
        self, t, y, x, beta, scale, f, clock, add=0.0, mult=1.0, require_jump=None
    ):
        hazard = self.hazard[t] + self.own * clock
        p = -np.expm1(-hazard)
        sigma = scale * np.exp(f) * mult
        z = (y - beta * x - add) / sigma
        raw = z + p * self.mean[t]
        jump = np.abs(raw) > self.j.cutoff
        core = (
            self.log_body
            - (self.df + 1) / 2 * np.log1p((raw / self.body_scale) ** 2 / self.df)
            - hazard
        )
        side = raw > 0
        xi = np.where(side, self.shape[0], self.shape[1])
        b = np.where(side, self.sp[0][t], self.sp[1][t])
        e = np.maximum(abs(raw) - self.j.cutoff, 0) / b
        gpd = -np.log(b) - np.where(
            xi > 1e-10, (1 + 1 / np.maximum(xi, 1e-10)) * np.log1p(xi * e), e
        )
        tail = np.log(p) + np.log(np.where(side, self.pp[t], 1 - self.pp[t])) + gpd
        ll = np.where(jump, tail, core) - np.log(sigma)
        if require_jump is not None:
            ll = np.where(jump == require_jump, ll, -np.inf)
        return (
            ll,
            self.gas.advance(f, np.where(jump, 0.0, self.gas.score(z)), self.spill[t]),
            self.decay * clock + (1 - self.decay) * jump,
        )

    def prefilter(self, x, y, anchor, scale):
        f = np.full_like(scale, self.gas.location)
        clock = np.zeros_like(scale)
        logw = np.zeros_like(scale)
        for t, ret in enumerate(y):
            ll, f, clock = self.step(t, ret, x[t], anchor, scale, f, clock)
            logw += ll
        return logw - logsumexp(logw), f, clock


def known_onset_scores(
    density, x, y, pre, anchor, scale, state, kind, mark, local_scale
):
    """Marginal likelihood on an isolated-onset design. All arms share a no-background-jump onset."""
    logw, f, clock = state
    amp, tail, sub = mark
    # A reversal can be blocked by a spontaneous tail mark on day one.
    # Integrate the two mutually exclusive branches, then filter both forward.
    branch = np.repeat([0, 1], len(amp)) if kind == "O" else np.zeros(len(amp), int)
    if kind == "O":
        amp = np.tile(amp, 2)
        tail = np.tile(tail, 2)
    beta = anchor[:, None]
    scale = scale[:, None]
    ll = logw[:, None] - np.log(len(mark[0]))
    f = f[:, None]
    clock = clock[:, None]
    result = []
    for h in range(6):
        t = pre + h
        add = 0.0
        mult = 1.0
        b = beta
        if kind == "B":
            b = beta + amp * np.exp2(-h / tail)
        elif kind == "V":
            mult = np.sqrt(1 + amp * np.exp2(-h / tail))
        elif h == 0:
            add = local_scale * amp
        elif h == 1:
            add = np.where(branch == 1, 0.0, -local_scale * amp * tail)
        delta, f, clock = density.step(
            t,
            y[t],
            x[t],
            b,
            scale,
            f,
            clock,
            add,
            mult,
            require_jump=False
            if h == 0
            else (branch == 1 if kind == "O" and h == 1 else None),
        )
        ll = ll + delta
        if h in (0, 1, 3, 5):
            result.append(
                logsumexp(ll) - (np.log(2.0) if kind == "O" and h == 0 else 0.0)
            )
    return np.array(result)


def mark_atoms(marks, kind):
    """Exact discrete onset prior; the independent partial reversal is integrated later."""
    if kind in ("V", "B"):
        keys = ["V"] if kind == "V" else ["short", "persistent"]
        rates = np.array([marks.params[k]["rate"] for k in keys])
        size = []
        tail = []
        weight = []
        for k, p in zip(keys, rates / rates.sum(), strict=True):
            a = np.sort(
                marks.episodes.loc[marks.episodes.kind == k, "amplitude"].to_numpy()
            )
            size.extend(a)
            tail.extend(np.full(len(a), marks.params[k]["half"]))
            weight.extend(np.full(len(a), p / len(a)))
        return np.array(size), np.array(tail), np.array(weight), None
    size = []
    sub = []
    weight = []
    for g in [0, 1]:
        d = marks.o.loc[marks.o.subtype == g]
        frac = len(d) / len(marks.o)
        pos = np.sort(d.loc[d.amplitude > 0, "amplitude"].to_numpy())
        neg = np.sort(d.loc[d.amplitude < 0, "amplitude"].to_numpy())
        p = (-neg.mean()) / (pos.mean() - neg.mean())
        for a, p0 in [(neg, 1 - p), (pos, p)]:
            size.extend(a)
            sub.extend(np.full(len(a), g))
            weight.extend(np.full(len(a), frac * p0 / len(a)))
    return (
        np.array(size),
        np.array(sub),
        np.array(weight),
        np.sort(marks.o.loc[marks.o.subtype == 1, "fraction"].to_numpy()),
    )


def conditional_likelihood(density, x, y, pre, anchor, scale, state, kind, atoms, grid):
    """Exact onset marginal, then nested conditional quadrature over the posterior.

    Sampling from the onset posterior resolves narrow support without changing the
    simulator, priors or observations. A one-sided exact zero is valid evidence.
    """
    logw, f, clock = state
    amp, tail, weights, reverse = atoms
    b = anchor[:, None]
    s = scale[:, None]
    market = x[pre]
    first, ff, cc = density.step(
        pre,
        y[pre],
        market,
        b + amp if kind == "B" else b,
        s,
        f[:, None],
        clock[:, None],
        add=grid["scale"] * amp if kind == "O" else 0,
        mult=np.sqrt(1 + amp) if kind == "V" else 1,
        require_jump=False,
    )
    joint = logw[:, None] + first + np.log(weights)
    total = logsumexp(joint)
    if np.isneginf(total):
        return {p: np.full(4, -np.inf) for p in (6, 7)}
    cp = np.cumsum(np.exp(joint.ravel() - total))
    cp /= cp[-1]
    ix = np.searchsorted(cp, grid["ranks"][:, 0], side="right").clip(max=len(cp) - 1)
    ia, im = np.unravel_index(ix, joint.shape)
    f = ff[ia, im]
    clock = cc[ia, im]
    b = anchor[ia]
    s = scale[ia]
    a = amp[im]
    t = tail[im]
    n = len(ix)
    if kind == "O":
        frac = np.where(
            t == 1, reverse[(grid["ranks"][:, 1] * len(reverse)).astype(int)], 0.0
        )
        # Each possible censoring outcome maps to a different recovered background
        # return; its density contributes only on that branch's physical support.
        branch = np.repeat([0, 1], n)
        f, clock, b, s, a, frac = (np.tile(v, 2) for v in (f, clock, b, s, a, frac))
    ll = np.zeros_like(f)
    result = {p: [total] for p in (6, 7)}
    for h in range(1, 6):
        ti = pre + h
        value, f, clock = density.step(
            ti,
            y[ti],
            x[ti],
            b + (a * np.exp2(-h / t) if kind == "B" else 0),
            s,
            f,
            clock,
            add=np.where(branch == 1, 0.0, -grid["scale"] * a * frac)
            if kind == "O" and h == 1
            else 0.0,
            mult=np.sqrt(1 + a * np.exp2(-h / t)) if kind == "V" else 1.0,
            require_jump=(branch == 1) if kind == "O" and h == 1 else None,
        )
        ll += value
        if h in (1, 3, 5):
            for p in (6, 7):
                k = 2**p
                llpart = np.r_[ll[:k], ll[n : n + k]] if kind == "O" else ll[:k]
                result[p].append(total + logsumexp(llpart) - np.log(k))
    return {p: np.asarray(v) for p, v in result.items()}


def exact_single_mark(density, x, y, pre, anchor, scale, state, kind, atoms):
    # O has an additional latent reversal. Its approved conditional quadrature
    # was checked in the primary run; this appendix enumerates only B and V.
    if kind == "O":
        raise ValueError("O also has latent reversal marks")
    amp, half, prior, _ = atoms
    w, f, clock = state
    b = anchor[:, None]
    sig = scale[:, None]
    gain = amp if kind == "B" else 0.0
    factor = np.sqrt(1 + amp) if kind == "V" else 1.0
    ll, ff, cc = density.step(
        pre,
        y[pre],
        x[pre],
        b + gain,
        sig,
        f[:, None],
        clock[:, None],
        mult=factor,
        require_jump=False,
    )
    joint = w[:, None] + ll + np.log(prior)
    a, m = np.nonzero(np.isfinite(joint))
    if not len(a):
        return np.full(4, -np.inf)
    ll = joint[a, m]
    f = ff[a, m]
    clock = cc[a, m]
    amp = amp[m]
    decay = np.exp2(-1 / half[m])
    b = anchor[a]
    sig = scale[a]
    result = [logsumexp(ll)]
    for h in range(1, 6):
        g = amp * decay**h
        v, f, clock = density.step(
            pre + h,
            y[pre + h],
            x[pre + h],
            b + (g if kind == "B" else 0),
            sig,
            f,
            clock,
            mult=np.sqrt(1 + g) if kind == "V" else 1.0,
        )
        ll += v
        if h in (1, 3, 5):
            result.append(logsumexp(ll))
    return np.array(result)
