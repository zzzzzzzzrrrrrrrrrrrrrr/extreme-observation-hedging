"""Adjust calibrated state masses to an explicitly declared target prior."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from hedging.domain import MECHANISMS
from .api.probabilities import Probabilities, normalize_log_scores, probability_vector

__all__ = ["adjust_prior"]


def adjust_prior(
    calibrated: Probabilities,
    *,
    target_prior: Mapping[str, float],
    target_prior_id: str,
) -> Probabilities:
    """Apply label shift using the calibrated population's measured class mass."""
    if calibrated.stage != "calibrated":
        raise ValueError("Prior adjustment requires calibrated probabilities")
    calibrated.verify()
    assert calibrated.calibration_effective_prior is not None
    source = probability_vector(calibrated.calibration_effective_prior)
    target = probability_vector(target_prior)
    if ((target > 0) & (source == 0)).any():
        raise ValueError("Positive target mass outside calibration source support")
    rows = calibrated.rows.copy()
    ok = rows.status.eq("available")
    p = rows.loc[ok, list(MECHANISMS)].to_numpy(dtype=float)
    # Work in log space even for very small positive source masses.
    supported = (target > 0) & (source > 0)
    log_ratio = np.full(len(source), -np.inf)
    log_ratio[supported] = np.log(target[supported]) - np.log(source[supported])
    with np.errstate(divide="ignore"):
        weighted = np.log(p) + log_ratio
    positive = np.isfinite(weighted).any(axis=1)
    adjusted = np.full_like(p, np.nan)
    if positive.any():
        adjusted[positive] = normalize_log_scores(weighted[positive])
    rows.loc[ok, list(MECHANISMS)] = adjusted
    rows.loc[rows.index[ok][~positive], "status"] = "zero_adjusted_mass"
    return replace(
        calibrated,
        rows=rows,
        stage="target_adjusted",
        target_prior=dict(target_prior),
        target_prior_id=target_prior_id,
        prior_rule_id="label-shift-v1",
    )
