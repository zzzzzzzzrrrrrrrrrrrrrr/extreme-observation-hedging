"""Paired response to a known added beta component on unknown real backgrounds."""

import numpy as np
import pandas as pd

__all__ = ["summarize_beta_response"]


def summarize_beta_response(rows, *, endpoint, draws, seed):
    """Compare endpoint changes relative to each path's untouched counterpart.

    These are intervention-response errors, never historical true-beta errors.
    Shared calendar blocks retain all overlapping groups and signs in bootstrap
    draws. Intervals condition on the fitted feature settings and selected groups.
    Both estimators and both counterfactual variants must be available.
    """
    keys = ["focus_id", "block_id", "scenario", "sign"]
    names = ["own_beta_change", "pooled_beta_change"]
    if not {*keys, "day", "focal_injection", *names}.issubset(rows):
        raise ValueError("Require keyed observed estimates and actual focal injections")
    if (
        not isinstance(endpoint, int)
        or isinstance(endpoint, bool)
        or endpoint < 0
        or not isinstance(draws, int)
        or isinstance(draws, bool)
        or draws < 2
        or not isinstance(seed, int)
        or isinstance(seed, bool)
        or seed < 0
    ):
        raise ValueError("Require a nonnegative endpoint/seed and at least two draws")
    if rows[keys + ["day"]].isna().any().any() or rows.duplicated(keys + ["day"]).any():
        raise ValueError("Require unique nonmissing path/day keys")
    data = rows.loc[rows.day.eq(endpoint), keys + ["focal_injection", *names]].copy()
    if data.empty or len(data) != len(rows[keys].drop_duplicates()):
        raise ValueError("Every planned path needs its declared endpoint delivery")
    if (
        np.isinf(data[names].to_numpy(float)).any()
        or not np.isfinite(data.focal_injection).all()
    ):
        raise ValueError("Estimates may be NaN but injections must be finite")
    baseline = data.loc[data.scenario.eq("baseline")]
    if (
        baseline.empty
        or baseline.sign.ne(0).any()
        or baseline.focal_injection.ne(0).any()
    ):
        raise ValueError("Require an unmodified baseline for every focus and block")
    pair = ["focus_id", "block_id"]
    data = data.merge(
        baseline[pair + names].rename(
            columns={name: f"baseline_{name}" for name in names}
        ),
        on=pair,
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if data._merge.ne("both").any():
        raise ValueError("Missing unmodified counterpart")
    complete = data[names + [f"baseline_{name}" for name in names]].notna().all(axis=1)
    data["available"] = complete
    for method, name in zip(("single", "pooled"), names, strict=True):
        response = data[name] - data[f"baseline_{name}"]
        data[f"{method}_response"] = response.where(complete)
        data[f"{method}_squared_error"] = (
            (response - data.focal_injection).pow(2).where(complete)
        )
    data["squared_error_difference"] = (
        data.pooled_squared_error - data.single_squared_error
    )
    blocks = sorted(data.block_id.unique())
    weights = np.random.default_rng(seed).multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), size=draws
    )
    summary = []
    for (scenario, sign), group in data.groupby(["scenario", "sign"], sort=True):
        count = group.groupby("block_id").available.sum().reindex(blocks, fill_value=0)
        sums = (
            group.groupby("block_id")
            .squared_error_difference.sum()
            .reindex(blocks, fill_value=0.0)
        )
        denominator = weights @ count.to_numpy()
        samples = np.divide(
            weights @ sums.to_numpy(),
            denominator,
            out=np.full(draws, np.nan),
            where=denominator > 0,
        )
        finite = int(np.isfinite(samples).sum())
        supported_blocks = int(count.gt(0).sum())
        status = (
            "available"
            if finite == draws and supported_blocks >= 2
            else "insufficient_bootstrap_support"
        )
        lower, upper = (
            np.quantile(samples, [0.025, 0.975])
            if status == "available"
            else [np.nan, np.nan]
        )
        summary.append(
            {
                "scenario": scenario,
                "sign": sign,
                "planned_paths": len(group),
                "supported_paths": int(group.available.sum()),
                "supported_blocks": supported_blocks,
                "single_response": group.single_response.mean(),
                "pooled_response": group.pooled_response.mean(),
                "single_response_mse": group.single_squared_error.mean(),
                "pooled_response_mse": group.pooled_squared_error.mean(),
                "mse_difference": group.squared_error_difference.mean(),
                "lower": lower,
                "upper": upper,
                "bootstrap_draws": draws,
                "finite_draws": finite,
                "interval_status": status,
            }
        )
    return {"paths": data.drop(columns="_merge"), "summary": pd.DataFrame(summary)}
