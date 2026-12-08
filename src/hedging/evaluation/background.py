"""Conditional background diagnostics for the approved fixed/FHS comparison.

Callers supply post-mapping observations already processed by the same causal
EW reference. Imports perform no reads, fitting, generation or output writes.
The shared real-data support and complete trading calendar define every metric.
"""

from dataclasses import asdict
from itertools import combinations
from numbers import Integral

import numpy as np
import pandas as pd

from .inference import family_interval


__all__ = ["diagnose_group", "summarize_background"]

METHODS = ("A", "H")
GROUP_SIZE = 10
ACF_COLUMN = "residual"
METRICS = (
    "residual_corr_rmse",
    "joint_tail",
    "marginal_tail3",
    "pressure_tail_increment",
    "residual_scale",
    "abs_residual_acf_lag1",
    "abs_residual_acf_lag5",
    "abs_residual_acf_lag20",
)


def _correlation(left, right):
    if len(left) < 2:
        return np.nan
    left, right = left - left.mean(), right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator > 0 else np.nan


def _calendar_sessions(calendar):
    sessions = pd.Index(getattr(calendar, "sessions", calendar), name="session")
    if (
        sessions.empty
        or sessions.hasnans
        or not sessions.is_unique
        or not sessions.is_monotonic_increasing
    ):
        raise ValueError("Supply the complete ordered trading-session calendar")
    return sessions


def diagnose_group(group_id, frames, calendar, pressure, *, min_pairs=60):
    """Compare one ten-stock real/A/H group on a fixed real support mask.

    Frames need series_id, session, residual and standardized_residual. Residual
    means the raw pre-update residual after the return mapping and common EW.
    Pressure is a complete boolean session-indexed Series, determined from the
    previously frozen market rule. It is not fitted or inferred here.

    Correlations, scale, marginal tails and ACF require min_pairs per component;
    joint tails require min_pairs complete ten-stock dates. Pressure requires
    min_pairs total observations and at least one per regime for each stock.
    The latter is a computability rule, not evidence of adequate tail precision.
    """
    if set(frames) != {"real", *METHODS}:
        raise ValueError("Supply exactly the real, A and H observation frames")
    if (
        isinstance(min_pairs, bool)
        or not isinstance(min_pairs, Integral)
        or min_pairs < 2
        or pd.isna(group_id)
    ):
        raise ValueError("Name the group and declare at least two supported pairs")
    sessions = _calendar_sessions(calendar)
    if (
        not isinstance(pressure, pd.Series)
        or not pressure.index.is_unique
        or len(pressure) != len(sessions)
        or not pressure.index.isin(sessions).all()
        or pressure.isna().any()
        or not pd.api.types.is_bool_dtype(pressure)
    ):
        raise ValueError("Pressure must declare one boolean for every market session")
    pressure_values = pressure.reindex(sessions).to_numpy(dtype=bool)
    required = ["session", "series_id", "residual", "standardized_residual"]
    for frame in frames.values():
        if (
            not frame.columns.is_unique
            or not set(required).issubset(frame)
            or frame[["session", "series_id"]].isna().any().any()
            or frame.duplicated(["session", "series_id"]).any()
            or not frame.session.isin(sessions).all()
        ):
            raise ValueError(
                "Observation frames need unique keys on the declared calendar"
            )
    stocks = pd.Index(frames["real"].series_id.drop_duplicates(), name="series_id")
    if len(stocks) != GROUP_SIZE or any(
        set(frame.series_id) != set(stocks) for frame in frames.values()
    ):
        raise ValueError("Every comparison must retain the same planned ten stocks")
    grid = pd.MultiIndex.from_product([sessions, stocks])
    arrays = {}
    for method, frame in frames.items():
        aligned = frame.set_index(["session", "series_id"]).reindex(grid)
        arrays[method] = {
            column: aligned[column].to_numpy(dtype=float).reshape(len(sessions), -1)
            for column in ("residual", "standardized_residual")
        }
    real = arrays["real"]
    valid = np.isfinite(real["residual"]) & np.isfinite(real["standardized_residual"])
    checks = []
    for method, values in arrays.items():
        checks.append(
            {
                "group_id": group_id,
                "kind": "numeric",
                "check": f"{method}_no_infinite_residual_values",
                "passed": all(not np.isinf(value).any() for value in values.values()),
            }
        )
        if method != "real":
            checks.append(
                {
                    "group_id": group_id,
                    "kind": "numeric",
                    "check": f"{method}_finite_on_fixed_real_support",
                    "passed": all(
                        np.isfinite(value[valid]).all() for value in values.values()
                    ),
                }
            )
    records, coverage = [], []

    def add_component(metric, component, count, values, *, supported, **extra):
        coverage.append(
            {
                "group_id": group_id,
                "metric": metric,
                "component": component,
                "valid_pairs": count,
                "minimum_pairs": min_pairs,
                "supported": bool(supported),
                "real_value": values["real"],
                "A_value": values["A"],
                "H_value": values["H"],
                **extra,
            }
        )
        return values, supported

    def publish(metric, components, *, scale=False, correlation=False):
        reference = np.array([item[0]["real"] for item in components])
        support = np.array([item[1] for item in components], dtype=bool)
        reference_valid = np.isfinite(reference) & ((reference > 0) if scale else True)
        for method in METHODS:
            values = np.array([item[0][method] for item in components])
            candidate_valid = np.isfinite(values) & ((values > 0) if scale else True)
            if not support.all():
                status, reason = "unscoreable", "insufficient_fixed_real_support"
            elif not reference_valid.all():
                status, reason = "unscoreable", "undefined_real_statistic"
            elif not candidate_valid.all():
                status, reason = "unscoreable", "undefined_candidate_statistic"
            else:
                status, reason = "available", ""
            error = np.nan
            if status == "available":
                if scale:
                    error = float(np.abs(np.log(values / reference)).mean())
                elif correlation:
                    error = float(np.sqrt(np.square(values - reference).mean()))
                else:
                    error = float(np.abs(values - reference).mean())
            records.append(
                {
                    "group_id": group_id,
                    "method": method,
                    "metric": metric,
                    "real_value": 0.0 if correlation else reference.mean(),
                    "value": error if correlation else values.mean(),
                    "error": error,
                    "status": status,
                    "reason": reason,
                    "components_required": len(components),
                    "components_supported": int(support.sum()),
                    "components_defined": int(
                        (reference_valid & candidate_valid).sum()
                    ),
                    "minimum_pairs": min_pairs,
                    "acf_quantity": f"abs({ACF_COLUMN})" if "acf" in metric else "",
                }
            )

    components = []
    for left, right in combinations(range(GROUP_SIZE), 2):
        use = valid[:, left] & valid[:, right]
        values = {
            method: _correlation(
                data["residual"][use, left], data["residual"][use, right]
            )
            for method, data in arrays.items()
        }
        components.append(
            add_component(
                "residual_corr_rmse",
                f"{stocks[left]!r}/{stocks[right]!r}",
                int(use.sum()),
                values,
                supported=use.sum() >= min_pairs,
            )
        )
    publish("residual_corr_rmse", components, correlation=True)

    complete = valid.all(axis=1)
    joint_values = {}
    for method, data in arrays.items():
        z = data["standardized_residual"][complete]
        joint_values[method] = (
            float(((np.abs(z) > 3).sum(axis=1) >= 2).mean())
            if len(z) and np.isfinite(z).all()
            else np.nan
        )
    component = add_component(
        "joint_tail",
        "all_ten_stocks",
        int(complete.sum()),
        joint_values,
        supported=complete.sum() >= min_pairs,
    )
    publish("joint_tail", [component])

    for metric in ("marginal_tail3", "pressure_tail_increment", "residual_scale"):
        components = []
        for column, stock in enumerate(stocks):
            use = valid[:, column]
            pressure_count = int((use & pressure_values).sum())
            other_count = int((use & ~pressure_values).sum())
            supported = use.sum() >= min_pairs
            if metric == "pressure_tail_increment":
                supported = supported and pressure_count > 0 and other_count > 0
            values = {}
            for method, data in arrays.items():
                residual = data["residual"][use, column]
                z = data["standardized_residual"][use, column]
                if (
                    not len(z)
                    or not np.isfinite(z).all()
                    or not np.isfinite(residual).all()
                ):
                    value = np.nan
                elif metric == "residual_scale":
                    value = np.std(residual, ddof=1) if len(residual) > 1 else np.nan
                elif metric == "marginal_tail3":
                    value = np.mean(np.abs(z) > 3)
                elif pressure_count > 0 and other_count > 0:
                    selected_pressure = pressure_values[use]
                    tails = np.abs(z) > 3
                    value = (
                        tails[selected_pressure].mean()
                        - tails[~selected_pressure].mean()
                    )
                else:
                    value = np.nan
                values[method] = float(value)
            components.append(
                add_component(
                    metric,
                    repr(stock),
                    int(use.sum()),
                    values,
                    supported=supported,
                    pressure_observations=pressure_count,
                    other_observations=other_count,
                )
            )
        publish(metric, components, scale=metric == "residual_scale")

    for lag in (1, 5, 20):
        metric = f"abs_residual_acf_lag{lag}"
        components = []
        for column, stock in enumerate(stocks):
            # Slice calendar positions first. Dropping gaps first would invent lags.
            use = valid[lag:, column] & valid[:-lag, column]
            values = {}
            for method, data in arrays.items():
                absolute = np.abs(data[ACF_COLUMN][:, column])
                values[method] = _correlation(absolute[lag:][use], absolute[:-lag][use])
            components.append(
                add_component(
                    metric,
                    repr(stock),
                    int(use.sum()),
                    values,
                    supported=use.sum() >= min_pairs,
                    calendar_lag=lag,
                )
            )
        publish(metric, components)
    metrics = pd.DataFrame(records)
    metrics["diagnostic_numeric_pass"] = all(row["passed"] for row in checks)
    return {
        "metrics": metrics,
        "coverage": pd.DataFrame(coverage),
        "checks": pd.DataFrame(checks),
    }


def summarize_background(
    group_metrics, *, numerical_checks, draws=999, confidence=0.95, seed=2026120811
):
    """Bootstrap all planned groups and apply the prespecified diagnostic gate.

    Missing metric support stays attached to its original planned group in every
    resample. The statistic averages the fixed common scoreable groups; a draw
    with no support remains undefined, and the existing interval API returns NaN
    limits. These are conditional simulation intervals, not independent real years.
    External post-mapping numerical/protocol checks must be supplied as a frame
    with group_id/check/passed. Diagnostic residual checks alone do not establish
    that the upstream return mapping passed its own numerical checks.
    """
    if (
        isinstance(draws, bool)
        or not isinstance(draws, Integral)
        or draws < 2
        or isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or seed < 0
        or not 0 < confidence < 1
    ):
        raise ValueError("Declare bootstrap draws, confidence and a nonnegative seed")
    required = {
        "group_id",
        "method",
        "metric",
        "error",
        "status",
        "reason",
        "diagnostic_numeric_pass",
    }
    if (
        not required.issubset(group_metrics)
        or group_metrics.empty
        or group_metrics[["group_id", "method", "metric"]].isna().any().any()
        or group_metrics.duplicated(["group_id", "method", "metric"]).any()
        or set(group_metrics.method) != set(METHODS)
        or set(group_metrics.metric) != set(METRICS)
    ):
        raise ValueError("Retain every declared group, method and diagnostic metric")
    groups = pd.Index(group_metrics.group_id.drop_duplicates(), name="group_id")
    expected = pd.MultiIndex.from_product([groups, METRICS, METHODS])
    actual = pd.MultiIndex.from_frame(group_metrics[["group_id", "metric", "method"]])
    if len(actual) != len(expected) or not expected.isin(actual).all():
        raise ValueError("Unscoreable groups and metrics must retain explicit rows")
    numeric = group_metrics.error.to_numpy(dtype=float)
    available = group_metrics.status.eq("available").to_numpy()
    if (
        np.isinf(numeric).any()
        or (numeric < 0).any()
        or not np.array_equal(np.isfinite(numeric), available)
    ):
        raise ValueError("Available metric errors must be finite and nonnegative")
    rows, comparisons = [], []
    for metric in METRICS:
        selected = group_metrics.loc[group_metrics.metric.eq(metric)]
        wide = selected.pivot(
            index="group_id", columns="method", values="error"
        ).reindex(groups)
        common = wide.notna().all(axis=1)
        real_supported = (
            (
                ~selected.reason.isin(
                    ["insufficient_fixed_real_support", "undefined_real_statistic"]
                )
            )
            .groupby(selected.group_id)
            .all()
        )
        paired = wide.assign(difference=(wide.H - wide.A).where(common)).reset_index()
        comparisons.append(paired.assign(metric=metric, paired=common.to_numpy()))
        count = int(common.sum())
        if count and len(groups) >= 2:
            interval = asdict(
                family_interval(
                    paired,
                    independent_group="group_id",
                    statistic=lambda sample: sample.difference.mean(),
                    draws=draws,
                    confidence=confidence,
                    seed=seed,
                )
            )
            status = (
                "available"
                if interval["finite_draws"] == draws
                else "undefined_bootstrap_draws"
            )
        else:
            interval = dict(
                estimate=paired.difference.mean(),
                lower=np.nan,
                upper=np.nan,
                confidence=confidence,
                draws=draws,
                finite_draws=0,
            )
            status = (
                "no_paired_groups" if not count else "fewer_than_two_planned_groups"
            )
        rows.append(
            {
                "metric": metric,
                "planned_groups": len(groups),
                "real_supported_groups": int(real_supported.sum()),
                "paired_groups": count,
                "unscoreable_groups": len(groups) - count,
                "A_error": wide.loc[common, "A"].mean(),
                "H_error": wide.loc[common, "H"].mean(),
                "status": status,
                "seed": seed,
                **interval,
            }
        )
    intervals = pd.DataFrame(rows)
    diagnostic_pass = (
        group_metrics.diagnostic_numeric_pass.notna().all()
        and group_metrics.diagnostic_numeric_pass.eq(True).all()
    )
    external_complete = False
    external_pass = True
    checks = numerical_checks
    if checks is not None:
        if (
            not {"group_id", "check", "passed"}.issubset(checks)
            or checks[["group_id", "check"]].isna().any().any()
            or checks.duplicated(["group_id", "check"]).any()
            or not checks.group_id.isin(groups).all()
        ):
            raise ValueError(
                "External checks need unique declared group/check identities"
            )
        external_complete = set(checks.group_id) == set(groups)
        external_pass = bool(
            checks.passed.notna().all() and checks.passed.eq(True).all()
        )
    worsening = intervals.loc[
        intervals.status.eq("available") & intervals.lower.gt(0), "metric"
    ].tolist()
    candidate_failures = group_metrics.loc[
        group_metrics.reason.eq("undefined_candidate_statistic"),
        ["group_id", "method", "metric"],
    ].to_dict("records")
    corr = intervals.set_index("metric").loc["residual_corr_rmse"]
    unavailable = intervals.loc[~intervals.status.eq("available"), "metric"].tolist()
    if not diagnostic_pass or not external_pass:
        decision, reason = "stop", "failed_numeric_or_protocol_check"
    elif worsening:
        decision, reason = "stop", "clear_diagnostic_worsening"
    elif candidate_failures:
        decision, reason = (
            "inconclusive",
            "candidate_statistic_undefined_on_real_support",
        )
    elif not external_complete:
        decision, reason = "inconclusive", "post_mapping_checks_not_established"
    elif unavailable:
        decision, reason = "inconclusive", "unavailable_diagnostic_interval"
    elif not corr["upper"] < 0:
        decision, reason = "inconclusive", "correlation_improvement_not_established"
    else:
        decision, reason = (
            "proceed_to_downstream",
            "correlation_improves_without_flagged_worsening",
        )
    return {
        "comparisons": pd.concat(comparisons, ignore_index=True),
        "intervals": intervals,
        "gate": {
            "decision": decision,
            "reason": reason,
            "diagnostic_numeric_pass": bool(diagnostic_pass),
            "external_checks_complete": external_complete,
            "external_checks_pass": external_pass,
            "worsening_metrics": worsening,
            "candidate_failures": candidate_failures,
            "unavailable_metrics": unavailable,
            "metric_support": intervals[
                [
                    "metric",
                    "planned_groups",
                    "real_supported_groups",
                    "paired_groups",
                    "finite_draws",
                ]
            ].to_dict("records"),
            "conditional_on": "fixed real 2010 reference, market design, parameters and fitted EW rule",
            "support": "predeclared real-supported groups, with every planned group retained in bootstrap",
            "interpretation": "Cross-zero intervals do not establish equivalence; no multiplicity adjustment.",
        },
    }
