"""Paired descriptive alarms for historical-panel intervention screens."""

from math import ceil
from numbers import Integral, Real

import numpy as np
import pandas as pd

__all__ = ["evaluate_pooling_screen"]

_METHODS = ("single", "pooled")
_PATH = ["focus_id", "block_id", "scenario", "sign"]
_KEY = [*_PATH, "method"]


def _parameters(window, probability, draws, seed):
    for name, value, minimum in (
        ("window", window, 1),
        ("draws", draws, 2),
        ("seed", seed, 0),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer >= {minimum}")
        if value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if (
        isinstance(probability, (bool, np.bool_))
        or not isinstance(probability, Real)
        or not np.isfinite(probability)
        or not 0 < probability < 1
    ):
        raise ValueError("Specify a finite probability strictly between zero and one")


def _paths(frame, window, *, calibration):
    scores = [f"score_{i:02}" for i in range(window)]
    if (
        not isinstance(frame, pd.DataFrame)
        or frame.empty
        or not frame.columns.is_unique
        or not set([*_KEY, *scores]).issubset(frame)
    ):
        raise ValueError(
            "Supply nonempty keyed paths with every scheduled score column"
        )
    if frame[_KEY].isna().any().any() or frame.duplicated(_KEY).any():
        raise ValueError("Path identities must be present and unique")
    if not frame.method.isin(_METHODS).all():
        raise ValueError("Compare exactly the single and pooled methods")
    if not frame.scenario.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Scenarios need nonempty names")
    if (
        not frame.sign.map(
            lambda x: isinstance(x, Integral) and not isinstance(x, (bool, np.bool_))
        ).all()
        or not frame.sign.isin((-1, 0, 1)).all()
    ):
        raise ValueError("Signs must be integers in {-1, 0, 1}")
    if not frame.groupby(_PATH, sort=False).size().eq(2).all():
        raise ValueError("Omitted method delivery: every path needs single and pooled")
    baseline = frame.scenario.eq("baseline")
    if not baseline.any() or frame.loc[baseline, "sign"].ne(0).any():
        raise ValueError("Every screen needs baseline paths with sign zero")
    if calibration and not baseline.all():
        raise ValueError("Calibration accepts only baseline paths")
    expected = pd.MultiIndex.from_frame(frame.loc[baseline, ["focus_id", "block_id"]])
    supplied = pd.MultiIndex.from_frame(frame[["focus_id", "block_id"]])
    if not supplied.isin(expected).all():
        raise ValueError("Every development path needs its corresponding baseline")
    schedule = (
        frame.loc[baseline, ["focus_id", "block_id"]]
        .drop_duplicates()
        .merge(frame[["scenario", "sign"]].drop_duplicates(), how="cross")
    )
    expected_paths = pd.MultiIndex.from_frame(schedule[_PATH])
    delivered_paths = pd.MultiIndex.from_frame(frame[_PATH])
    if not expected_paths.isin(delivered_paths).all():
        raise ValueError("Omitted paired scenario delivery on the baseline schedule")
    try:
        values = frame[scores].to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError) as error:
        raise ValueError("Path scores must be numeric or missing") from error
    if np.isinf(values).any():
        raise ValueError("Path scores cannot be infinite")
    result = frame[_KEY].reset_index(drop=True).copy()
    own = np.isfinite(values).all(axis=1)
    result["own_available"] = own
    common = result.groupby(_PATH, sort=False).own_available.transform("all")
    result["status"] = np.select(
        [~own, ~common],
        ["scores_unavailable", "counterpart_unavailable"],
        default="available",
    )
    result["max_abs_score"] = np.nan
    result.loc[own, "max_abs_score"] = np.abs(values[own]).max(axis=1)
    return result, values


def _paired_intervals(paths, *, draws, seed):
    keys = paths[_PATH].drop_duplicates().reset_index(drop=True)
    comparison = keys.copy()
    for method in _METHODS:
        rows = paths.loc[paths.method.eq(method), [*_PATH, "alarm", "delay"]]
        comparison = comparison.merge(
            rows.rename(
                columns={"alarm": f"alarm_{method}", "delay": f"delay_{method}"}
            ),
            on=_PATH,
            how="left",
            validate="one_to_one",
        )
    comparison["alarm_difference"] = comparison.alarm_pooled - comparison.alarm_single
    comparison["delay_difference"] = comparison.delay_pooled - comparison.delay_single
    blocks = sorted(paths.block_id.unique(), key=str)
    weights = np.random.default_rng(seed).multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), size=draws
    )
    output = []
    metrics = ["alarm_difference", "delay_difference"]
    for (scenario, sign), group in comparison.groupby(["scenario", "sign"], sort=True):
        available = group.loc[group[metrics].notna().all(axis=1)]
        count = (
            available.groupby("block_id", sort=False)
            .size()
            .reindex(blocks, fill_value=0)
        )
        sums = (
            available.groupby("block_id", sort=False)[metrics]
            .sum()
            .reindex(blocks, fill_value=0.0)
        )
        denominator = weights @ count.to_numpy()
        numerators = weights @ sums.to_numpy()
        bootstrap = np.divide(
            numerators,
            denominator[:, None],
            out=np.full_like(numerators, np.nan, dtype=float),
            where=denominator[:, None] > 0,
        )
        finite = int(np.isfinite(bootstrap).all(axis=1).sum())
        supported_blocks = int(count.gt(0).sum())
        if not len(available):
            status = "no_common_support"
        elif supported_blocks < 2:
            status = "insufficient_supported_blocks"
        elif finite < draws:
            status = "undefined_bootstrap_draws"
        else:
            status = "available"
        if status == "available":
            lower, upper = np.quantile(bootstrap, [0.025, 0.975], axis=0)
        else:
            lower = upper = np.full(len(metrics), np.nan)
        row = {
            "scenario": scenario,
            "sign": sign,
            "planned_paths": len(group),
            "matched_paths": len(available),
            "excluded_paths": len(group) - len(available),
            "planned_blocks": len(blocks),
            "supported_blocks": supported_blocks,
            "bootstrap_draws": draws,
            "finite_draws": finite,
            "undefined_draws": draws - finite,
            "interval_status": status,
        }
        for i, metric in enumerate(metrics):
            row[metric] = available[metric].mean()
            row[f"{metric}_lower"] = lower[i]
            row[f"{metric}_upper"] = upper[i]
        output.append(row)
    return pd.DataFrame(output)


def evaluate_pooling_screen(
    calibration: pd.DataFrame,
    development: pd.DataFrame,
    *,
    window: int,
    probability: float,
    draws: int,
    seed: int,
) -> dict[str, pd.DataFrame]:
    """Calibrate baseline exceedances and compare paired intervention paths.

    Inputs have focus_id, block_id, scenario, sign, method and score_00 through
    score_{window-1:02}. Methods are single and pooled; scores are signed.
    Baseline means no *additional* intervention in a historical panel, not a
    known N state. Each declared scenario/sign must cover every baseline
    focus/block, and both methods must deliver every path. A present NaN denotes
    unavailable information; only complete paths available to both methods enter
    calibration and paired summaries. Thresholds use each method's pathwise
    maximum absolute score and the ceil((1-probability)*(n+1)) order statistic.
    Strict threshold exceedance is an alarm; undetected delays equal window.

    The caller supplies independent calibration and development periods and
    identical block IDs for observations sharing calendar windows. Bootstrap
    resamples whole development blocks, with the same weights for every stock,
    intervention and method. The 95% intervals condition on frozen thresholds,
    selected stocks and peer groups; they exclude calibration/model uncertainty.
    Undefined draws are counted, never dropped or redrawn; their intervals stay
    unavailable. One historical year cannot establish generalization, true
    N/B accuracy, or economic hedge improvement.
    """
    _parameters(window, probability, draws, seed)
    cal, _ = _paths(calibration, window, calibration=True)
    paths, values = _paths(development, window, calibration=False)
    cuts = []
    for method in _METHODS:
        selected = cal.loc[cal.method.eq(method)]
        available = selected.loc[selected.status.eq("available"), "max_abs_score"]
        n = len(available)
        rank = ceil((1 - probability) * (n + 1))
        if rank > n:
            raise ValueError(
                "Too few common calibration paths for the declared threshold"
            )
        cuts.append(
            {
                "method": method,
                "threshold": float(
                    np.partition(available.to_numpy(), rank - 1)[rank - 1]
                ),
                "calibration_paths": n,
                "planned_calibration_paths": len(selected),
                "excluded_calibration_paths": len(selected) - n,
                "order_statistic": rank,
                "probability": probability,
            }
        )
    thresholds = pd.DataFrame(cuts)
    paths["threshold"] = paths.method.map(thresholds.set_index("method").threshold)
    paths["alarm"] = np.nan
    paths["delay"] = np.nan
    available = paths.status.eq("available").to_numpy()
    hit = (
        np.abs(values[available])
        > paths.loc[available, "threshold"].to_numpy()[:, None]
    )
    alarms = hit.any(axis=1)
    paths.loc[available, "alarm"] = alarms.astype(float)
    paths.loc[available, "delay"] = np.where(alarms, hit.argmax(axis=1), window)
    summary = (
        paths.groupby(["method", "scenario", "sign"], sort=True)
        .agg(
            planned_paths=("focus_id", "size"),
            supported_paths=("alarm", "count"),
            alarm_rate=("alarm", "mean"),
            mean_delay=("delay", "mean"),
        )
        .reset_index()
    )
    summary["excluded_paths"] = summary.planned_paths - summary.supported_paths
    paired = _paired_intervals(paths, draws=draws, seed=seed)
    return {
        "thresholds": thresholds,
        "paths": paths,
        "summary": summary,
        "paired": paired,
    }
