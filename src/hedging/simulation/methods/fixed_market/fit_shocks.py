"""Fit the final stock-intervention law on the fixed 2006–2009 market design."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .break_calibration import break_sample, corrected_rates
from .interventions import conditional_variance, fit_increment, stock_return
from .marks import bp_marks, fit_episodes, fit_o, ols, separated_events


__all__ = ["StockShockFit", "fit_stock_shocks"]


@dataclass(frozen=True)
class StockShockFit:
    """Components of the original O, excess-V, net-B and robust-B fits."""

    o_marks: pd.DataFrame
    episode_marks: pd.DataFrame
    v_marks: pd.DataFrame
    o_fit: dict
    v2_episodes: dict
    net_b_episodes: dict
    final_episodes: dict
    median_abs_b: float
    null_guard_counts: list[int]


def _null_path(
    background,
    ids,
    beta,
    scales,
    real_y,
    reference,
    seed,
    rep,
    *,
    batch_reference,
    rf=None,
):
    """Use a separate seeded constant-beta path and the historical missingness per stock."""
    x = background.x
    y = np.empty_like(real_y)
    guard = 0
    for j, stock in enumerate(ids):
        rng = np.random.default_rng([seed, int(stock), rep])
        path, _ = background.draw_with_flags(rng)
        raw = beta[j] * x + scales[j] * path.stock_innovations
        valid = np.isfinite(real_y[:, j])
        if rf is not None:
            guard += int(np.count_nonzero(valid & (raw + rf < -0.95)))
            raw = stock_return(raw, rf)
        y[:, j] = np.where(valid, raw, np.nan)
    if batch_reference:
        residuals = np.asarray(reference(x, y), dtype=float)
    else:
        residuals = np.column_stack([reference(x, stock) for stock in y.T])
    if residuals.shape != y.shape:
        raise ValueError(
            "Reference residuals must retain all market sessions and stock columns"
        )
    return y, residuals, guard


def _cluster_weights(n, seed):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=9999)


def _fit_o_rate(real_good, real_flags, nulls, marks):
    """Calibrate the daily O proxy on the intersection with each of two nulls."""
    counts = np.zeros((real_good.shape[1], 3), dtype=np.int64)
    for residuals in nulls:
        _, good, flags = bp_marks(residuals)
        both = good & real_good
        counts += np.column_stack(
            [
                (both & real_flags).sum(axis=0),
                (both & flags).sum(axis=0),
                both.sum(axis=0),
            ]
        )
    observed, background, matched = counts.sum(axis=0)
    if not matched or marks.empty:
        raise ValueError(
            "O calibration requires matched days and usable empirical marks"
        )
    raw, bg = observed / matched, background / matched
    r, n, d = (_cluster_weights(len(counts), 529331) @ counts).T
    if np.any(d == 0):
        raise ValueError(
            "O stock bootstrap has no matched support in one or more draws"
        )
    # Preserve the historical subtraction order for archived floating-point fields.
    lo, hi = np.quantile(r / d - n / d, [0.025, 0.975])
    return dict(
        raw=raw,
        background=bg,
        incremental=max(raw - bg, 0.0),
        paired_low=lo,
        paired_high=hi,
        samples=len(marks),
        raw_denominator=int(matched // 2),
        partial=marks.subtype.mean(),
    )


def _break_totals(x, y, residuals, beta, initial, ids, years, rep):
    """Aggregate each detected event on the same issuer/year exposure clock as its null."""
    _, _, outliers = bp_marks(residuals)
    long = ols(x, y, 63)
    rows = []
    for kind, k in (("short", 5), ("persistent", 20)):
        events, ok = break_sample(
            x,
            y,
            outliers,
            long,
            ols(x, y, k),
            k,
            initial[kind]["half"],
            separated_events,
            beta=beta,
        )
        by_year = pd.concat(
            [
                pd.DataFrame(
                    dict(
                        stock=ids,
                        year=year,
                        exposure=ok[years[:-60] == year].sum(axis=0),
                    )
                )
                for year in np.unique(years[:-60])
            ]
        ).set_index(["stock", "year"])
        fields = ["count", "score", "energy", "truth_score"]
        if events.empty:
            by_year[fields] = 0.0
        else:
            events = events.assign(
                stock=ids[events.column], year=years[events.day], count=1
            )
            by_year = by_year.join(
                events.groupby(["stock", "year"])[fields].sum()
            ).fillna(0)
        rows.append(by_year.reset_index().assign(kind=kind, rep=rep))
    return pd.concat(rows, ignore_index=True)


def _fit_net_breaks(rows, initial, ids):
    """Subtract a matched constant-beta false-positive rate and apply the v3 support rule."""
    weights = np.vstack(
        [np.ones(len(ids), dtype=int), _cluster_weights(len(ids), 529382)]
    )
    results = {}
    for kind in ("short", "persistent"):
        required = ["count", "exposure", "score", "energy", "truth_score"]
        sample = rows.loc[rows.kind.eq(kind)].sort_values(["stock", "rep", "year"])

        def totals(part):
            return (
                part.groupby("stock")[required]
                .sum()
                .reindex(ids, fill_value=0)
                .to_numpy()
            )

        real = totals(sample.loc[sample.rep.eq(-1)])
        null = totals(sample.loc[sample.rep.ge(0)])
        fit = corrected_rates(weights @ real, weights @ null)
        lower = np.quantile(fit["rate_diff"][1:], 0.05)
        pi, pi_q = fit["pi"][0], fit["pi_q"][0]
        gain = fit["gain_corrected"][0]
        supported = bool(lower > 0 and pi >= 0.1 and 0.1 <= pi_q <= 1 and gain > 0)
        robust = (
            (fit["pi"][1:] >= 0.1) & (fit["pi_q"][1:] >= 0.1) & (fit["pi_q"][1:] <= 1)
        )
        results[kind] = dict(
            rate=fit["net_rate"][0] if supported else 0.0,
            gain=gain if supported else 0.0,
            half=initial[kind]["half"],
            bound=initial[kind]["bound"],
            supported=supported,
            weak_fraction=float(1.0 - np.mean(robust)),
            signed_rate_lower=float(lower),
            pi=float(pi),
            pi_q=float(pi_q),
        )
    return results


def fit_stock_shocks(
    *,
    sessions,
    stock_ids,
    stock_excess,
    residuals,
    anchor_beta,
    residual_scale,
    background,
    reference_residuals,
    risk_free_return,
    batch_reference=False,
):
    """Reproduce training marks and parameters, including the original independent null streams.

    Columns of both day-by-stock matrices follow the supplied cohort order. Stock
    excess returns use the eligible causal-reference observations; residuals have
    return units. Supply issuer medians of the usable training anchors. The
    callable reference_residuals(x, y) returns a one-dimensional causal reference
    residual series on the original clock, including all missing observations.
    For a matrix-capable equivalent implementation, pass batch_reference=True.
    """
    dates = pd.DatetimeIndex(sessions)
    ids = np.asarray(stock_ids)
    y, res = np.asarray(stock_excess, float), np.asarray(residuals, float)
    beta, scales = np.asarray(anchor_beta, float), np.asarray(residual_scale, float)
    x = np.asarray(background.x, float)
    if (
        dates.empty
        or dates.hasnans
        or dates.has_duplicates
        or not dates.is_monotonic_increasing
        or dates[0] != pd.Timestamp("2006-01-03")
        or dates[-1] != pd.Timestamp("2009-12-31")
    ):
        raise ValueError(
            "The final stock-shock fit requires the ordered 2006–2009 training sessions"
        )
    if (
        ids.ndim != 1
        or not len(ids)
        or len(set(ids)) != len(ids)
        or not np.issubdtype(ids.dtype, np.integer)
        or (ids <= 0).any()
        or x.shape != (len(dates),)
        or not np.isfinite(x).all()
        or y.shape != (len(dates), len(ids))
        or res.shape != y.shape
        or np.isinf(y).any()
        or np.isinf(res).any()
        or beta.shape != ids.shape
        or scales.shape != ids.shape
        or not np.isfinite(beta).all()
        or not (np.isfinite(scales) & (scales > 0)).all()
        or not np.isfinite(risk_free_return)
    ):
        raise ValueError(
            "Expected aligned market, selected stock observations, integer IDs and valid anchors"
        )
    o, good, flagged = fit_o(res)
    episodes, initial = fit_episodes(x, y, res)
    o["stock"], episodes["stock"] = ids[o.column], ids[episodes.column]
    nulls = [
        _null_path(
            background,
            ids,
            beta,
            scales,
            y,
            reference_residuals,
            529330,
            rep,
            batch_reference=batch_reference,
        )[1]
        for rep in range(2)
    ]
    o_fit = _fit_o_rate(good, flagged, nulls, o)

    def variance_ratio(e):
        return e**2 / conditional_variance(
            e,
            scales,
            background.spill,
            background.market_z,
            background.volatility,
            background.innovation,
        )

    v, v_fit, _ = fit_increment(variance_ratio(res), [variance_ratio(e) for e in nulls])
    v["stock"] = ids[v.column]
    v2 = {**initial, "V": v_fit}
    years = dates.year.to_numpy()
    counts = [_break_totals(x, y, res, None, initial, ids, years, -1)]
    guards = []
    for rep in range(8):
        yy, ee, n_guard = _null_path(
            background,
            ids,
            beta,
            scales,
            y,
            reference_residuals,
            529381,
            rep,
            rf=risk_free_return,
            batch_reference=batch_reference,
        )
        counts.append(_break_totals(x, yy, ee, beta, initial, ids, years, rep))
        guards.append(n_guard)
    net_b = _fit_net_breaks(pd.concat(counts, ignore_index=True), initial, ids)
    if net_b["short"]["supported"] or not net_b["persistent"]["supported"]:
        raise ValueError(
            "Recalibrated subtypes differ from the frozen persistent-only law"
        )
    final = {
        **net_b,
        "persistent": {**net_b["persistent"], "gain": initial["persistent"]["gain"]},
        "V": v_fit,
    }
    median_abs_b = float(
        episodes.loc[episodes.kind.eq("persistent"), "amplitude"].abs().median()
    )
    return StockShockFit(
        o, episodes, v, o_fit, v2, {**net_b, "V": v_fit}, final, median_abs_b, guards
    )
