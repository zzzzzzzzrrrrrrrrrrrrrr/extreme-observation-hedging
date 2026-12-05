"""Sufficient statistics for a false-positive-adjusted beta-break law."""

import numpy as np
import pandas as pd


def break_sample(x, y, outliers, long_fit, short_fit, k, half, separate, beta=None):
    """Apply the original disjoint-window detector and retain signed follow-up scores.

    Inputs are supplied by the owning reference and rolling-OLS implementations.
    Each record stores the score and design energy for the same valid follow-up days.
    """
    a, b, v, xx = [
        np.vstack([np.full_like(arr[:k], np.nan), arr[:-k]]) for arr in long_fit
    ]
    _, recent, _, short_xx = short_fit
    change = recent - b
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(v * (1 / short_xx + 1 / xx))
        stat = change / np.where(se > 0, se, np.nan)
    ok = np.isfinite(stat)
    ages = np.arange(1, 61)
    fade = np.exp2(-ages / half)
    events = []
    for day, j in separate(ok & (abs(stat) >= 2.58), 60):
        if day + 60 >= len(x):
            continue
        sl = slice(day + 1, day + 61)
        ys = y[sl, j]
        keep = np.isfinite(ys) & ~outliers[sl, j]
        if keep.sum() < 20:
            continue
        ys = ys[keep]
        xs = x[sl][keep]
        scale = np.sqrt(v[day, j])
        raw = change[day, j]
        pred = raw * xs * fade[keep] / scale
        target = (ys - a[day, j] - b[day, j] * xs) / scale
        true_target = (
            (ys - beta[j] * xs) / scale if beta is not None else np.zeros_like(ys)
        )
        row = dict(
            day=day,
            column=j,
            raw=raw,
            score=pred @ target,
            energy=pred @ pred,
            truth_score=pred @ true_target,
        )
        for label, select in (("early", ages[keep] <= 20), ("late", ages[keep] > 40)):
            row[label + "_score"] = pred[select] @ target[select]
            row[label + "_energy"] = pred[select] @ pred[select]
        events.append(row)
    return pd.DataFrame(events), ok[:-60]


def corrected_rates(real, background):
    """Arrays have final entries count, exposure, score, energy and oracle score."""

    def ratio(a, b):
        return np.divide(
            a,
            b,
            out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
            where=np.asarray(b) > 0,
        )

    nr, er, sr, qr, _ = np.asarray(real, float).T
    nb, eb, sb, qb, tb = np.asarray(background, float).T
    rr, rb = ratio(nr, er), ratio(nb, eb)
    difference = rr - rb
    net = np.maximum(0.0, difference)
    pi = ratio(net, rr)
    gr, gb = ratio(sr, qr), ratio(sb, qb)
    pi_q = 1 - (1 - pi) * ratio(ratio(qb, nb), ratio(qr, nr))
    return dict(
        real_rate=rr,
        bg_rate=rb,
        rate_diff=difference,
        net_rate=net,
        pi=pi,
        pi_q=pi_q,
        gain_real=gr,
        gain_bg=gb,
        gain_bg_known=ratio(tb, qb),
        gain_naive=ratio(gr, pi),
        gain_count=ratio(gr - (1 - pi) * gb, pi),
        gain_corrected=ratio(gr - (1 - pi_q) * gb, pi_q),
    )


class CoupledArrivalStream:
    """Preserve the archived O/V draws when a proposed v2 B is thinned by v3."""

    def __init__(self, rng, old_total, new_total):
        if not 0 <= new_total <= old_total <= 1:
            raise ValueError("New B hazard must be a thinning of the original hazard")
        self.rng, self.old, self.new = rng, old_total, new_total

    def random(self, size=None):
        draw = self.rng.random(size)
        if size is None and self.new <= draw < self.old:
            self.rng.random((1, 4))
        return draw
