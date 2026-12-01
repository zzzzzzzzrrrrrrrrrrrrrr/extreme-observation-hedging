"""Combine independent probability and conditional beta-level artifacts."""

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from .contracts import ExpertLevels, Forecasts, Probabilities

__all__ = ["combine_forecasts"]


def combine_forecasts(
    probabilities: Probabilities, experts: ExpertLevels, *, method_id: str
) -> Forecasts:
    """Publish an unclipped horizon forecast on every expected economic key."""
    probabilities.verify()
    experts.verify()
    if probabilities.stage != "target_adjusted":
        raise ValueError("Combination requires target-adjusted probabilities")
    # Valid target-adjusted records always carry both named priors.
    assert probabilities.target_prior is not None
    assert probabilities.calibration_effective_prior is not None
    if (
        probabilities.signals.identity != experts.signals.identity
        or probabilities.signals.content_id != experts.signals.content_id
        or probabilities.experiment != experts.experiment
        or probabilities.training_population_id != experts.training_population_id
    ):
        raise ValueError(
            "Components differ in source, clock, feature version, or training protocol/population"
        )
    keys = ["series_id", "signal_session"]
    expert_rows = experts.rows
    unique = pd.MultiIndex.from_frame(expert_rows[keys]).unique()
    scores = probabilities.rows.set_index(keys)
    if len(scores) != len(unique) or not unique.isin(scores.index).all():
        raise ValueError("Components cover different signals")
    aligned = scores.reindex(pd.MultiIndex.from_frame(expert_rows[keys])).reset_index(
        drop=True
    )
    mass = aligned[list(MECHANISMS)].to_numpy(dtype=float)
    levels = expert_rows[list(MECHANISMS)].to_numpy(dtype=float)
    rows = expert_rows.drop(columns=list(MECHANISMS)).copy()
    # A zero mass requires no counterpart estimate. Positive missing levels remain unknown.
    incomplete = ((mass > 0) & np.isnan(levels)).any(axis=1)
    use = rows.status.eq("available") & aligned.status.eq("available") & ~incomplete
    rows.loc[
        rows.status.eq("available") & ~aligned.status.eq("available"), "status"
    ] = aligned.status
    rows.loc[rows.status.eq("available") & incomplete, "status"] = "missing_expert"
    rows["beta_level"] = np.nan
    rows.loc[use, "beta_level"] = np.sum(
        mass[use] * np.nan_to_num(levels[use], nan=0), axis=1
    )
    return Forecasts(
        experts.signals,
        experts.experiment,
        method_id,
        rows,
        {
            "training_population_id": experts.training_population_id,
            "classifier": probabilities.model_id,
            "calibrator": probabilities.calibrator_id,
            "calibration_population_id": probabilities.calibration_population_id,
            "expert": experts.model_id,
            "prior_rule": probabilities.prior_rule_id,
            "target_prior_id": probabilities.target_prior_id,
            "target_prior": dict(probabilities.target_prior),
            "training_prior": dict(probabilities.training_prior),
            "calibration_effective_prior": dict(
                probabilities.calibration_effective_prior
            ),
        },
    )
