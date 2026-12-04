"""Beta prediction errors on held-out, known-truth simulation windows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.domain.mechanisms import mechanism_prior
from .coverage import _keys, _numbers, _paired, reconcile

__all__ = ["evaluate_beta_forecasts", "ForecastEvaluation"]


@dataclass(frozen=True)
class ForecastEvaluation:
    coverage: pd.DataFrame
    paired: pd.DataFrame
    summary: pd.DataFrame


def evaluate_beta_forecasts(
    expected,
    results,
    *,
    calendar,
    role,
    target_prior,
    allowed_exclusions,
    allowed_truth_exclusions=(),
):
    """Score common, horizon-specific forecast support under a named class prior.

    Supply independently planned long rows with source_id, clock_id, series_id,
    signal_session, horizon, target_session, split, mechanism, true_beta,
    truth_status and base_weight. Simulation supervision supplies true_beta
    and its status. The plan supplies keys even where both methods have no fit.
    Each results table is the corresponding forecast delivery on that scope.
    Declare permitted truth exclusions separately from missing model predictions.
    """
    if role not in {"tuning", "final_evaluation"} or not expected.split.eq(role).all():
        raise ValueError("Specify a single held-out simulation comparison role")
    if isinstance(target_prior, pd.Series):
        if not target_prior.index.is_unique:
            raise ValueError("A target prior needs unique mechanism names")
        target_prior = target_prior.to_dict()
    prior = mechanism_prior(target_prior)
    keys = ["source_id", "clock_id", "series_id", "signal_session", "horizon"]
    truth = expected.copy()
    _keys(truth, keys, "Expected forecast scores")
    if (
        truth.empty
        or not truth.clock_id.eq(calendar.clock_id).all()
        or not truth.horizon.isin([2, 3]).all()
    ):
        raise ValueError(
            "Use two- and three-session forecasts on the specified market clock"
        )
    if not truth.mechanism.isin(MECHANISMS).all() or truth.truth_status.isna().any():
        raise ValueError(
            "Every scheduled score needs a named mechanism and truth status"
        )
    if (
        isinstance(allowed_truth_exclusions, str)
        or not truth.truth_status.isin({"available", *allowed_truth_exclusions}).all()
    ):
        raise ValueError(
            "Unexpected truth status outside the prespecified truth exclusions"
        )
    _numbers(truth, ["base_weight", "true_beta"], allow_missing=True)
    if (
        truth.base_weight.isna().any()
        or (truth.base_weight < 0).any()
        or not truth.true_beta.notna().eq(truth.truth_status.eq("available")).all()
    ):
        raise ValueError("Truth availability or base weights are invalid")
    horizons = truth[["signal_session", "horizon"]].drop_duplicates()
    targets = {
        (s, h): calendar.shift(s, h)
        for s, h in horizons.itertuples(index=False, name=None)
    }
    for row in truth.itertuples(index=False):
        target = targets[row.signal_session, row.horizon]
        if (
            target is None
            and (pd.notna(row.target_session) or row.truth_status == "available")
        ) or (
            target is not None
            and (pd.isna(row.target_session) or row.target_session != target)
        ):
            raise ValueError("Truth target disagrees with its horizon and market clock")
    coverage = reconcile(
        truth, results, keys=keys, allowed_exclusions=allowed_exclusions
    )
    common = _paired(coverage, keys)
    coverage = coverage.merge(
        truth[keys + ["truth_status"]], on=keys, validate="many_to_one"
    )
    common = truth.loc[
        truth.truth_status.eq("available") & truth.base_weight.gt(0)
    ].merge(common, on=keys, validate="one_to_one")
    weights = []
    for h in sorted(truth.horizon.unique()):
        rows = common.loc[common.horizon.eq(h)].copy()
        log_masses = {}
        for state in MECHANISMS:
            mask = rows.mechanism.eq(state)
            if not mask.any():
                if prior[state] > 0:
                    raise ValueError(
                        f"Horizon {h} lacks common support for a positive target prior"
                    )
                continue
            base = rows.loc[mask, "base_weight"]
            maximum = base.max()
            scaled = base / maximum
            mass = scaled.sum()
            rows.loc[mask, "effective_weight"] = prior[state] * (scaled / mass)
            log_masses[state] = np.log(maximum) + np.log(mass)
        log_total = np.logaddexp.reduce(list(log_masses.values()))
        rows["comparison_log_prior"] = rows.mechanism.map(log_masses) - log_total
        rows["comparison_prior"] = np.exp(rows.comparison_log_prior)
        weights.append(rows)
    common = pd.concat(weights, ignore_index=True)
    paired_rows = []
    for method, frame in results.items():
        if "method_id" in frame and (
            frame.method_id.isna().any() or frame.method_id.nunique() != 1
        ):
            raise ValueError("Each forecast delivery must identify one fitted method")
        delivered = frame.merge(
            truth[keys + ["target_session"]],
            on=keys,
            suffixes=("", "_expected"),
            validate="one_to_one",
        )
        actual, target = delivered.target_session, delivered.target_session_expected
        if not (
            actual.eq(target).fillna(False) | (actual.isna() & target.isna())
        ).all():
            raise ValueError("Forecast and truth name different target dates")
        _numbers(delivered, ["beta_level"], allow_missing=True)
        available = delivered.status.eq("available")
        if not delivered.beta_level.notna().eq(available).all():
            raise ValueError(
                "Forecast beta_level must be present exactly on available rows"
            )
        checked = delivered.loc[available, keys + ["beta_level"]]
        rows = common.merge(checked, on=keys, validate="one_to_one")
        rows["error"] = rows.beta_level - rows.true_beta
        rows["squared_error"] = rows.error.pow(2)
        paired_rows.append(rows.assign(method=method))
    paired = pd.concat(paired_rows, ignore_index=True)
    weighted = paired.assign(
        weighted_error=paired.error * paired.effective_weight,
        weighted_squared=paired.squared_error * paired.effective_weight,
    )
    summary = (
        weighted.groupby(["method", "horizon"], sort=False)
        .agg(
            paired_windows=("true_beta", "size"),
            bias=("weighted_error", "sum"),
            mse=("weighted_squared", "sum"),
        )
        .reset_index()
    )
    summary["rmse"] = summary.mse.pow(0.5)
    return ForecastEvaluation(coverage, paired, summary)
