"""Paired, synchronized resampling of dates or independent simulation groups."""

from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np
import pandas as pd

__all__ = [
    "calendar_block_interval",
    "family_interval",
    "Interval",
    "summarize_development",
    "summarize_simulation_comparison",
    "summarize_real_comparison",
]


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    draws: int
    finite_draws: int


def _integer(value, minimum):
    return (
        isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum
    )


def _percentile_interval(data, samples, statistic, *, draws, confidence):
    estimate = float(statistic(data))
    if not np.isfinite(estimate):
        raise ValueError("The comparison statistic is unavailable on the full sample")
    values = np.fromiter(
        (float(statistic(sample)) for sample in samples), dtype=float, count=draws
    )
    finite = int(np.isfinite(values).sum())
    if finite == draws:
        tail = (1 - confidence) / 2
        lo, hi = np.quantile(values, [tail, 1 - tail])
    else:
        # An undefined draw is reported. Dropping it would condition the interval
        # on a favorable pattern of available dates or class support.
        lo = hi = np.nan
    return Interval(estimate, float(lo), float(hi), confidence, draws, finite)


def _random_settings(draws, confidence, seed):
    if not _integer(draws, 2) or not _integer(seed, 0) or not 0 < confidence < 1:
        raise ValueError(
            "Supply at least two replicates, a nonnegative seed and confidence in (0,1)"
        )
    return np.random.default_rng(seed)


def calendar_block_interval(
    daily, *, calendar, first, last, statistic, block_length, draws, confidence, seed
):
    """Moving-block percentile interval on a complete market-session grid.

    daily has one row per session with every stock/method contribution to the
    same paired statistic summarized on that date. Include dates without usable
    intervals explicitly. Contiguous nonwrapping blocks are sampled uniformly
    with replacement and the concatenated draw is truncated to the original
    length. The statistic receives repeated date rows in their sampled order.
    """
    rng = _random_settings(draws, confidence, seed)
    first, last = calendar.position(first), calendar.position(last)
    sessions = calendar.sessions[first : last + 1]
    if (
        len(sessions) < 2
        or not _integer(block_length, 1)
        or block_length > len(sessions)
    ):
        raise ValueError("Choose a valid block length on at least two market sessions")
    if (
        daily.session.isna().any()
        or not daily.session.is_unique
        or len(daily) != len(sessions)
        or not daily.session.isin(sessions).all()
    ):
        raise ValueError(
            "Supply one row per expected calendar date, including unscoreable dates"
        )
    if "clock_id" in daily and not daily.clock_id.eq(calendar.clock_id).all():
        raise ValueError("Block inference uses another market clock")
    data = (
        daily.set_index("session")
        .reindex(sessions)
        .rename_axis("session")
        .reset_index()
    )
    length = len(data)
    offsets = np.arange(block_length)
    nblocks = (length + block_length - 1) // block_length

    def selections():
        for _ in range(draws):
            starts = rng.integers(0, length - block_length + 1, size=nblocks)
            yield data.iloc[(starts[:, None] + offsets).ravel()[:length]]

    return _percentile_interval(
        data, selections(), statistic, draws=draws, confidence=confidence
    )


def family_interval(rows, *, independent_group, statistic, draws, confidence, seed):
    """Resample whole independent simulation groups with all methods and windows.

    The column must identify shared-innovation groups across related families.
    If the frozen plan declares one family per independent group, family_id is
    appropriate. For an equal-group or nested statistic, group by the supplied
    resample_group column. It identifies each sampled occurrence, including
    repeated copies of the same original family.
    """
    rng = _random_settings(draws, confidence, seed)
    if "resample_group" in rows:
        raise ValueError(
            "resample_group is reserved for the sampled cluster occurrence"
        )
    if rows[independent_group].isna().any():
        raise ValueError("Missing independent simulation group")
    grouped = rows.groupby(independent_group, sort=False, observed=True)
    groups = list(grouped.indices.values())
    data = rows.assign(resample_group=grouped.ngroup().to_numpy())
    if len(groups) < 2:
        raise ValueError("Need at least two independent simulation groups")

    def selections():
        for _ in range(draws):
            chosen = rng.integers(0, len(groups), size=len(groups))
            blocks = [groups[g] for g in chosen]
            occurrence = np.repeat(
                np.arange(len(chosen)), [len(block) for block in blocks]
            )
            yield rows.iloc[np.concatenate(blocks)].assign(resample_group=occurrence)

    return _percentile_interval(
        data, selections(), statistic, draws=draws, confidence=confidence
    )


def _unavailable_interval(estimate, settings, status):
    return dict(
        estimate=estimate,
        lower=np.nan,
        upper=np.nan,
        confidence=settings["confidence"],
        draws=settings["draws"],
        finite_draws=0,
        status=status,
    )


def _summary_methods(frame):
    """Accept the named method index emitted by existing evaluation summaries."""
    result = frame.copy()
    named_index = [name for name in result.index.names if name is not None]
    if named_index and any(name not in result.columns for name in named_index):
        result = result.reset_index()
    if "method" not in result and "method_id" in result:
        result = result.rename(columns={"method_id": "method"})
    if not result.columns.is_unique or "method" not in result:
        raise ValueError("Summary inputs need uniquely named columns and a method")
    return result


def _paired_summary_wide(rows, keys, metric, methods):
    """Require all declared deliveries; expose numerical exclusions separately."""
    required = [*keys, "method", metric]
    if (
        not set(required).issubset(rows)
        or rows[required[:-1]].isna().any().any()
        or rows.duplicated([*keys, "method"]).any()
        or set(rows.method) != set(methods)
    ):
        raise ValueError(
            "Expected unique complete summary keys for all declared methods"
        )
    if not rows.groupby(keys, observed=True, sort=False).size().eq(len(methods)).all():
        raise ValueError("A declared summary unit is missing a method delivery")
    values = rows[metric].to_numpy(dtype=float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError("Squared-loss summaries must be nonnegative or explicitly NaN")
    return rows.pivot(index=keys, columns="method", values=metric).reindex(
        columns=methods
    )


def _validate_simulation_schedule(beta, replay):
    """Retain one family/group mapping across both horizons and loss tables."""
    if "horizon" not in beta or set(beta.horizon) != {2, 3}:
        raise ValueError("Report both approved beta forecast horizons, 2 and 3")
    for frame in (beta, replay):
        if not {"family_id", "innovation_group_id"}.issubset(frame):
            raise ValueError("Simulation summaries need family and innovation group")
        if frame[["family_id", "innovation_group_id"]].isna().any().any():
            raise ValueError(
                "Simulation family and innovation groups cannot be missing"
            )
        if not frame.groupby("family_id").innovation_group_id.nunique().eq(1).all():
            raise ValueError("A family cannot change its independent innovation group")
    if set(beta.family_id) != set(replay.family_id):
        raise ValueError(
            "Beta and hedge summaries must retain the same planned families"
        )
    if any(
        set(beta.loc[beta.horizon.eq(horizon), "family_id"]) != set(replay.family_id)
        for horizon in (2, 3)
    ):
        raise ValueError("Every planned family needs both beta forecast horizons")
    groups = pd.concat(
        [frame[["family_id", "innovation_group_id"]] for frame in (beta, replay)]
    )
    if not groups.groupby("family_id").innovation_group_id.nunique().eq(1).all():
        raise ValueError("Beta and hedge summaries disagree on shared innovations")


def _real_summary_wide(daily, methods, *, calendar, first, last):
    """Require complete method deliveries and identical supported stock-days."""
    wide = _paired_summary_wide(daily, ["session"], "gross_mse", methods)
    if "paired_stocks" not in daily:
        raise ValueError("Real daily risk must retain its paired stock counts")
    counts = daily.paired_stocks.to_numpy(dtype=float)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
        or not daily.groupby("session").paired_stocks.nunique().eq(1).all()
        or not daily.gross_mse.notna().eq(daily.paired_stocks.gt(0)).all()
    ):
        raise ValueError("Real methods must share the same explicit paired stock-days")
    if "clock_id" in daily and not daily.clock_id.eq(calendar.clock_id).all():
        raise ValueError("Real daily summaries use another calendar")
    start, end = calendar.position(first), calendar.position(last)
    sessions = calendar.sessions[start : end + 1]
    if len(wide) != len(sessions) or not wide.index.isin(sessions).all():
        raise ValueError("Real inference must retain every declared market session")
    wide = wide.reindex(sessions).rename_axis("session").reset_index()
    return wide


def summarize_development(
    beta_rows,
    simulation_replays,
    real_daily,
    *,
    calendar,
    first,
    last,
    uncertainty,
    methods,
    comparisons,
    simulation_events=None,
    real_events=None,
):
    """Summarize frozen development results with paired existing CI operators.

    This function accepts result tables and performs no input reads or writes.
    Simulation losses average families on common support across all methods;
    complete innovation groups are resampled. Real losses first average paired
    stocks within dates in the supplied replay_daily, then weight dates equally.
    Calendar blocks preserve all dates, including dates without usable pairs.
    Differences are candidate minus comparator, so negative favors candidate.
    Intervals condition on the fitted models, simulator law and market design.
    """
    random_settings = {key: uncertainty[key] for key in ("draws", "confidence", "seed")}
    draws = random_settings["draws"]
    means, intervals, coverage = [], [], []

    beta = _summary_methods(beta_rows)
    replay = _summary_methods(simulation_replays)
    _validate_simulation_schedule(beta, replay)

    simulation_tables = [
        ("simulation_beta", horizon, "mse", beta.loc[beta.horizon.eq(horizon)])
        for horizon in (2, 3)
    ]
    simulation_tables.append(("simulation_hedge", 2, "gross_mse", replay))
    for domain, horizon, metric, rows in simulation_tables:
        keys = ["family_id", "innovation_group_id"]
        wide = _paired_summary_wide(rows, keys, metric, methods)
        paired = wide.loc[wide.notna().all(axis=1)].reset_index()
        unit_count = len(paired)
        group_count = paired.innovation_group_id.nunique()
        context = {"domain": domain, "horizon": horizon, "metric": metric}
        coverage.append(
            {
                **context,
                "unit": "family",
                "planned_units": len(wide),
                "paired_units": unit_count,
                "excluded_units": len(wide) - unit_count,
                "independent_groups": group_count,
            }
        )
        for method in methods:
            means.append(
                {
                    **context,
                    "method": method,
                    "estimate": paired[method].mean(),
                    "weighting": "equal_family_on_common_support",
                    "paired_units": unit_count,
                }
            )
        for method, baseline in comparisons:
            sample = paired.assign(difference=paired[method] - paired[baseline])
            if group_count >= 2:
                result = asdict(
                    family_interval(
                        sample,
                        independent_group="innovation_group_id",
                        statistic=lambda data: data.difference.mean(),
                        **random_settings,
                    )
                )
                result["status"] = "available"
            else:
                result = _unavailable_interval(
                    sample.difference.mean(),
                    random_settings,
                    "fewer_than_two_independent_groups",
                )
            intervals.append(
                {
                    **context,
                    "method": method,
                    "baseline": baseline,
                    "paired_units": unit_count,
                    "independent_groups": group_count,
                    "resampling": "complete_innovation_groups",
                    "seed": random_settings["seed"],
                    **result,
                }
            )

    daily = _summary_methods(real_daily)
    real_wide = _real_summary_wide(
        daily, methods, calendar=calendar, first=first, last=last
    )
    usable = real_wide[list(methods)].notna().all(axis=1)
    context = {"domain": "real_hedge", "horizon": 2, "metric": "gross_mse"}
    coverage.append(
        {
            **context,
            "unit": "market_session",
            "planned_units": len(real_wide),
            "paired_units": int(usable.sum()),
            "excluded_units": int((~usable).sum()),
            "independent_groups": np.nan,
        }
    )
    for method in methods:
        means.append(
            {
                **context,
                "method": method,
                "estimate": real_wide[method].mean(),
                "weighting": "equal_date_after_paired_stock_average",
                "paired_units": int(usable.sum()),
            }
        )
    for method, baseline in comparisons:
        sample = real_wide.assign(difference=real_wide[method] - real_wide[baseline])
        if usable.any():
            result = asdict(
                calendar_block_interval(
                    sample,
                    calendar=calendar,
                    first=first,
                    last=last,
                    statistic=lambda data: data.difference.mean(),
                    block_length=uncertainty["real_calendar_block_length"],
                    **random_settings,
                )
            )
            result["status"] = (
                "available"
                if result["finite_draws"] == draws
                else "undefined_bootstrap_draws"
            )
        else:
            result = _unavailable_interval(np.nan, random_settings, "no_paired_dates")
        intervals.append(
            {
                **context,
                "method": method,
                "baseline": baseline,
                "paired_units": int(usable.sum()),
                "independent_groups": np.nan,
                "resampling": "synchronized_market_session_blocks",
                "block_length": uncertainty["real_calendar_block_length"],
                "seed": random_settings["seed"],
                **result,
            }
        )
    tables = {
        "means": pd.DataFrame(means),
        "paired_intervals": pd.DataFrame(intervals),
        "coverage": pd.DataFrame(coverage),
    }
    # Keep event summaries at their existing weighting and coverage. Their
    # conditional event population differs from the continuous replay above.
    if simulation_events is not None:
        tables["simulation_event_summary"] = _summary_methods(simulation_events)
    if real_events is not None:
        tables["real_event_summary"] = _summary_methods(real_events)
    return tables


def summarize_simulation_comparison(
    beta, replay, *, inference, environment_id, methods, comparisons
):
    """Compare family losses while retaining every planned group in resamples.

    Missing common support stays explicit. This differs from the development
    summary, whose bootstrap conditions on the common scoreable families.
    """
    beta, replay = _summary_methods(beta), _summary_methods(replay)
    _validate_simulation_schedule(beta, replay)
    settings = {key: inference[key] for key in ("draws", "confidence", "seed")}
    means, intervals = [], []
    work = [
        ("beta", horizon, "mse", beta.loc[beta.horizon.eq(horizon)])
        for horizon in (2, 3)
    ]
    work.append(("hedge", 2, "gross_mse", replay))
    for domain, horizon, metric, frame in work:
        keys = ["family_id", "innovation_group_id"]
        wide = _paired_summary_wide(frame, keys, metric, methods)
        usable = wide.notna().all(axis=1)
        wide = wide.where(usable, np.nan).reset_index()
        context = dict(
            evaluation_environment=environment_id,
            domain=domain,
            horizon=horizon,
            metric=metric,
        )
        for method in methods:
            means.append(
                {
                    **context,
                    "method": method,
                    "estimate": wide[method].mean(),
                    "planned_families": len(wide),
                    "paired_families": int(usable.sum()),
                }
            )
        for method, baseline in comparisons:
            sample = wide.assign(difference=wide[method] - wide[baseline])
            if usable.any() and sample.innovation_group_id.nunique() >= 2:
                result = asdict(
                    family_interval(
                        sample,
                        independent_group="innovation_group_id",
                        statistic=lambda rows: rows.difference.mean(),
                        **settings,
                    )
                )
                result["status"] = (
                    "available"
                    if result["finite_draws"] == settings["draws"]
                    else "undefined_bootstrap_draws"
                )
            else:
                result = _unavailable_interval(
                    sample.difference.mean(), settings, "insufficient_paired_groups"
                )
            intervals.append(
                {
                    **context,
                    "method": method,
                    "baseline": baseline,
                    "planned_families": len(sample),
                    "paired_families": int(usable.sum()),
                    "seed": settings["seed"],
                    "favorable_difference": "negative",
                    **result,
                }
            )
    return pd.DataFrame(means), pd.DataFrame(intervals)


def summarize_real_comparison(
    daily, *, calendar, first, last, inference, environment_id, methods, comparisons
):
    """Compare jointly supported daily losses on the complete market calendar.

    Each method receives identical date occurrences in the moving-block draw;
    dates without scoreable stock pairs remain in the supplied schedule.
    """
    daily = _summary_methods(daily)
    wide = _real_summary_wide(daily, methods, calendar=calendar, first=first, last=last)
    settings = {key: inference[key] for key in ("draws", "confidence", "seed")}
    block = inference["real_calendar_block_length"]
    means = pd.DataFrame(
        [
            dict(
                evaluation_environment=environment_id,
                method=method,
                metric="gross_mse",
                estimate=wide[method].mean(),
                paired_dates=int(wide[method].notna().sum()),
                planned_dates=len(wide),
            )
            for method in methods
        ]
    )
    intervals = []
    for method, baseline in comparisons:
        sample = wide.assign(difference=wide[method] - wide[baseline])
        if sample.difference.notna().any():
            result = asdict(
                calendar_block_interval(
                    sample,
                    calendar=calendar,
                    first=first,
                    last=last,
                    statistic=lambda rows: rows.difference.mean(),
                    block_length=block,
                    **settings,
                )
            )
            result["status"] = (
                "available"
                if result["finite_draws"] == settings["draws"]
                else "undefined_bootstrap_draws"
            )
        else:
            result = _unavailable_interval(np.nan, settings, "no_paired_dates")
        intervals.append(
            {
                "evaluation_environment": environment_id,
                "method": method,
                "baseline": baseline,
                "metric": "gross_mse",
                "planned_dates": len(sample),
                "paired_dates": int(sample.difference.notna().sum()),
                "block_length": block,
                "seed": settings["seed"],
                "favorable_difference": "negative",
                **result,
            }
        )
    return means, pd.DataFrame(intervals)
