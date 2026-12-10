"""Paired evaluation of frozen forecasts and their prespecified EW revisions."""

from dataclasses import asdict

import numpy as np
import pandas as pd

from hedging.evaluation.inference import calendar_block_interval, family_interval


CONTRASTS = (
    ("mixture_half", "mixture"),
    ("direct_half", "direct"),
    ("mixture_half", "EW"),
    ("direct_half", "EW"),
    ("mixture_half", "direct_half"),
    ("mixture", "EW"),
    ("direct", "EW"),
)


def summarize_beta_revisions(rows, *, uncertainty):
    """Weight matched target errors within family; bootstrap complete families.

    Input has one row per method and target, including truth and the previously
    declared comparison weights. Family ordering is canonical before resampling.
    """
    keys = [
        "family_id",
        "innovation_group_id",
        "horizon",
        "series_id",
        "signal_session",
        "target_session",
    ]
    methods = rows.method.unique().tolist()
    if set(methods) != {
        "EW",
        "mixture",
        "direct",
        "mixture_half",
        "direct_half",
    } or set(rows.horizon) != {2, 3}:
        raise ValueError("Retain the five declared strategies and horizons 2/3")
    if (
        not np.isfinite(rows[["true_beta", "effective_weight"]].to_numpy()).all()
        or rows.effective_weight.lt(0).any()
    ):
        raise ValueError("Truth and weights must be finite; weights cannot be negative")
    if rows.duplicated([*keys, "method"]).any():
        raise ValueError("Duplicate target/method delivery")
    groups = rows.groupby(keys, observed=True, sort=False)
    if not groups.size().eq(len(methods)).all():
        raise ValueError("Every method must retain every target")
    if (
        not groups.true_beta.nunique().eq(1).all()
        or not groups.effective_weight.nunique().eq(1).all()
    ):
        raise ValueError("Methods disagree on truth or comparison weights")
    if not rows.status.eq("available").all() or not np.isfinite(rows.beta_level).all():
        raise ValueError(
            "This comparison requires the archived complete common support"
        )
    if not rows.groupby("family_id").innovation_group_id.nunique().eq(1).all():
        raise ValueError("A family cannot change its innovation group")
    data = rows.assign(
        weighted_error=(rows.beta_level - rows.true_beta).pow(2) * rows.effective_weight
    )
    family_keys = ["family_id", "innovation_group_id", "horizon", "method"]
    sums = data.groupby(family_keys, observed=True).agg(
        weighted_error=("weighted_error", "sum"),
        weight=("effective_weight", "sum"),
    )
    if not sums.weight.gt(0).all():
        raise ValueError("Every family/horizon needs positive comparison weight")
    summaries = sums.assign(mse=sums.weighted_error / sums.weight).reset_index()
    results = {}
    for horizon, values in summaries.groupby("horizon", sort=True):
        wide = values.pivot(
            index=["family_id", "innovation_group_id"], columns="method", values="mse"
        ).reset_index()
        contrasts = {}
        for candidate, baseline in CONTRASTS:
            paired = wide.assign(difference=wide[candidate] - wide[baseline])
            interval = family_interval(
                paired,
                independent_group="innovation_group_id",
                statistic=lambda x: x.difference.mean(),
                **{key: uncertainty[key] for key in ("draws", "confidence", "seed")},
            )
            contrasts[f"{candidate} minus {baseline}"] = dict(
                difference=interval.estimate,
                relative_percent=100 * interval.estimate / wide[baseline].mean(),
                ci95=[interval.lower, interval.upper],
                finite_draws=interval.finite_draws,
            )
        results[str(horizon)] = dict(
            families=len(wide),
            mse={m: float(wide[m].mean()) for m in methods},
            contrasts=contrasts,
        )
    return results, summaries


def summarize_real_revisions(
    evaluation, replays, *, calendar, first, last, uncertainty
):
    """Reuse equal-stock/equal-date risk and synchronized calendar-block inference."""
    daily = evaluation.daily
    wide = daily.pivot(index="session", columns="method", values="gross_mse")
    if not daily.groupby("session").paired_stocks.nunique().eq(1).all():
        raise ValueError("Strategies must use identical daily stock support")
    turnover = pd.concat(
        [
            frame.groupby("session").hedge_turnover_proxy.sum().rename(method)
            for method, frame in replays.items()
        ],
        axis=1,
    ).reindex(wide.index)
    summary = evaluation.summary.set_index("method")
    mse = summary.gross_mse.to_dict()
    totals = turnover.sum().to_dict()
    contrasts = {}
    intervals = []
    for candidate, baseline in CONTRASTS:
        pair = pd.DataFrame(
            dict(
                session=wide.index,
                loss=(wide[candidate] - wide[baseline]).to_numpy(),
                turnover=(turnover[candidate] - turnover[baseline]).to_numpy(),
            )
        )
        common = dict(
            calendar=calendar,
            first=first,
            last=last,
            block_length=uncertainty["real_calendar_block_length"],
            **{key: uncertainty[key] for key in ("draws", "confidence", "seed")},
        )
        loss_ci = calendar_block_interval(
            pair, statistic=lambda x: x.loss.mean(), **common
        )
        turnover_ci = calendar_block_interval(
            pair, statistic=lambda x: x.turnover.sum(), **common
        )
        name = f"{candidate} minus {baseline}"
        contrasts[name] = dict(
            mse_difference=loss_ci.estimate,
            mse_relative_percent=100 * loss_ci.estimate / mse[baseline],
            mse_ci95=[loss_ci.lower, loss_ci.upper],
            turnover_difference=turnover_ci.estimate,
            turnover_relative_percent=100 * turnover_ci.estimate / totals[baseline],
            turnover_difference_ci95=[turnover_ci.lower, turnover_ci.upper],
        )
        for metric, interval in (
            ("gross_mse", loss_ci),
            ("turnover_proxy", turnover_ci),
        ):
            intervals.append(dict(comparison=name, metric=metric, **asdict(interval)))
    first_method = next(iter(replays))
    paired = evaluation.paired.loc[evaluation.paired.method.eq(first_method)]
    result = dict(
        planned_stocks=replays[first_method].series_id.nunique(),
        paired_stocks=paired.series_id.nunique(),
        paired_stock_days=len(paired),
        calendar_dates=len(wide),
        mse=mse,
        unhedged_mse=float(summary.unhedged_mse.iloc[0]),
        risk_elimination_percent=(100 * summary.hedge_effectiveness).to_dict(),
        turnover_proxy_2011=totals,
        coverage_status={
            method: frame.status.value_counts().to_dict()
            for method, frame in replays.items()
        },
        contrasts=contrasts,
    )
    return result, pd.DataFrame(intervals)
