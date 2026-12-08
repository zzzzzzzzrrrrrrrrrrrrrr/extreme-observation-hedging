"""Pathwise alarms with separate calibration and assessment resampling."""

from hashlib import sha256
from math import ceil
from numbers import Integral

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS

from .probabilities import _probability_values

__all__ = ["alarm_summary", "calibrate_alarm", "paired_alarm_summary"]

STATES = tuple(MECHANISMS)
WINDOW = 22
ALPHA = 0.05
ENVIRONMENTS = ("A", "H")


def _alarm_paths(frame, *, assessment, sort_families=False):
    keys = ["family_id", "mechanism", "offset"]
    required = [*keys, "innovation_group_id", *STATES]
    if not frame.columns.is_unique or not set(required).issubset(frame):
        raise ValueError("Alarm rows lack their family, group, offset or probabilities")
    if frame.empty or frame[required[:4]].isna().any().any():
        raise ValueError("Alarm identities cannot be empty or missing")
    if frame.duplicated(keys).any() or not frame.mechanism.isin(STATES).all():
        raise ValueError("Duplicate alarm keys or an unknown mechanism")
    if (
        not pd.api.types.is_integer_dtype(frame.offset)
        or pd.api.types.is_bool_dtype(frame.offset)
        or not frame.offset.between(0, WINDOW - 1).all()
    ):
        raise ValueError("Alarm offsets must be integer sessions from 0 through 21")
    _probability_values(frame)
    paths = frame.groupby(["family_id", "mechanism"], sort=False, observed=True)
    if not paths.size().eq(WINDOW).all():
        raise ValueError("Every family/mechanism must contain all 22 signal sessions")
    groups = frame.groupby("family_id", sort=False).innovation_group_id
    if not groups.nunique().eq(1).all():
        raise ValueError("A family cannot change its shared-innovation group")
    family_ids = pd.Index(frame.family_id.drop_duplicates(), name="family_id")
    if sort_families:
        family_ids = family_ids.sort_values()
    expected_states = STATES if assessment else ("N",)
    states_by_family = frame.groupby("family_id", sort=False).mechanism.agg(set)
    if not states_by_family.map(lambda x: set(expected_states).issubset(x)).all():
        raise ValueError(
            "Every assessment family needs four states; calibration needs N"
        )
    selected = frame.loc[frame.mechanism.isin(expected_states)]
    index = pd.MultiIndex.from_product(
        [family_ids, expected_states, range(WINDOW)], names=keys
    )
    scores = selected.set_index(keys).B.reindex(index).to_numpy(dtype=float)
    scores = scores.reshape(len(family_ids), len(expected_states), WINDOW)
    group_ids = groups.first().reindex(family_ids).to_numpy()
    return family_ids, group_ids, scores


def _threshold(maxima, *, allow_unavailable=False):
    rank = ceil((1 - ALPHA) * (len(maxima) + 1))
    if rank > len(maxima):
        if allow_unavailable:
            return np.nan, rank
        raise ValueError("Too few N paths for the prespecified finite 5% threshold")
    return float(np.partition(maxima, rank - 1)[rank - 1]), rank


def _group_indices(group_ids):
    indices = pd.Series(np.arange(len(group_ids))).groupby(group_ids, sort=False)
    return [group.to_numpy() for _, group in indices]


def _draw_groups(groups, rng):
    return np.concatenate(
        [groups[i] for i in rng.integers(len(groups), size=len(groups))]
    )


def _alarms(scores, threshold):
    hit = scores > threshold
    any_hit = hit.any(axis=2)
    delay = np.where(any_hit, hit.argmax(axis=2), WINDOW)
    return any_hit, delay


def _interval_limits(estimates, confidence):
    finite = int(np.isfinite(estimates).all(axis=(1, 2)).sum())
    if finite == len(estimates):
        tail = (1 - confidence) / 2
        lower, upper = np.quantile(estimates, [tail, 1 - tail], axis=0)
    else:
        # Retain undefined calibration draws rather than condition on those
        # with enough paths for a finite threshold.
        lower = upper = np.full(estimates.shape[1:], np.nan)
    return lower, upper, finite


def alarm_summary(
    calibration_probability_rows,
    assessment_probability_rows,
    *,
    draws=999,
    confidence=0.95,
    seed=2026120811,
):
    """Calibrate pathwise N alarms and resample complete innovation groups.

    The two independent roles are resampled separately on each draw. Every
    assessment sibling shares its sampled family occurrence, and the cutoff is
    recomputed from that draw's calibration N maxima. Intervals condition on the
    already fitted model, law and supplied market design; no model is refitted.
    If unequal cluster sizes leave a draw without enough calibration paths, its
    threshold is unavailable and all interval limits remain undefined.
    """
    if (
        isinstance(draws, bool)
        or not isinstance(draws, Integral)
        or draws < 2
        or not 0 < confidence < 1
        or isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or seed < 0
    ):
        raise ValueError("Declare at least two draws, a confidence level and a seed")
    cal_ids, cal_groups, calibration = _alarm_paths(
        calibration_probability_rows, assessment=False
    )
    ids, group_ids, scores = _alarm_paths(assessment_probability_rows, assessment=True)
    if set(cal_ids).intersection(ids) or set(cal_groups).intersection(group_ids):
        raise ValueError(
            "Calibration and assessment must have independent families/groups"
        )
    maxima = calibration[:, 0].max(axis=1)
    threshold, rank = _threshold(maxima)
    hit, delay = _alarms(scores, threshold)
    per_family = pd.MultiIndex.from_product(
        [ids, STATES], names=["family_id", "mechanism"]
    ).to_frame(index=False)
    per_family["innovation_group_id"] = np.repeat(group_ids, len(STATES))
    per_family["maximum_B_score"] = scores.max(axis=2).reshape(-1)
    per_family["alarm"] = hit.reshape(-1)
    per_family["capped_delay"] = delay.reshape(-1)
    per_family["first_alarm_offset"] = per_family.capped_delay.where(per_family.alarm)
    per_family["threshold"] = threshold
    summary = pd.DataFrame(
        {
            "mechanism": STATES,
            "families": len(ids),
            "alarms": hit.sum(axis=0),
            "alarm_rate": hit.mean(axis=0),
            "mean_capped_delay": delay.mean(axis=0),
            "threshold": threshold,
        }
    )
    calibration_groups = _group_indices(cal_groups)
    assessment_groups = _group_indices(group_ids)
    if min(len(calibration_groups), len(assessment_groups)) < 2:
        raise ValueError("Uncertainty requires at least two groups in each role")
    rng = np.random.default_rng(seed)
    estimates = np.full((draws, len(STATES), 2), np.nan)
    for draw in range(draws):
        cal_selection = _draw_groups(calibration_groups, rng)
        assessment_selection = _draw_groups(assessment_groups, rng)
        cutoff, _ = _threshold(maxima[cal_selection], allow_unavailable=True)
        if not np.isfinite(cutoff):
            continue
        sampled_hit, sampled_delay = _alarms(scores[assessment_selection], cutoff)
        estimates[draw, :, 0] = sampled_hit.mean(axis=0)
        estimates[draw, :, 1] = sampled_delay.mean(axis=0)
    lower, upper, finite = _interval_limits(estimates, confidence)
    intervals = []
    for state_index, state in enumerate(STATES):
        for metric_index, metric in enumerate(("alarm_rate", "mean_capped_delay")):
            intervals.append(
                {
                    "mechanism": state,
                    "metric": metric,
                    "estimate": float(summary.iloc[state_index][metric]),
                    "lower": float(lower[state_index, metric_index]),
                    "upper": float(upper[state_index, metric_index]),
                    "confidence": confidence,
                    "draws": draws,
                    "seed": seed,
                    "finite_draws": finite,
                    "unavailable_threshold_draws": draws - finite,
                    "status": (
                        "available" if finite == draws else "undefined_bootstrap_draws"
                    ),
                }
            )
    return {
        "threshold": threshold,
        "threshold_rank": rank,
        "calibration_families": len(cal_ids),
        "calibration_maxima": pd.DataFrame(
            {
                "family_id": cal_ids,
                "innovation_group_id": cal_groups,
                "maximum_B_score": maxima,
            }
        ),
        "per_family": per_family,
        "summary": summary,
        "intervals": pd.DataFrame(intervals),
    }


def _alarm_digest(rows):
    keys = ["family_id", "mechanism", "offset"]
    selected = rows.sort_values(keys)[
        [*keys, "innovation_group_id", "source_id", *STATES]
    ]
    return sha256(
        pd.util.hash_pandas_object(selected, index=False)
        .to_numpy(dtype="<u8")
        .tobytes()
    ).hexdigest()


def calibrate_alarm(probability_rows, *, training_environment, provenance=None):
    """Freeze a home cutoff from complete, already predicted tuning paths.

    The caller supplies only its fit's home tuning rows and verifies their role
    before prediction. This function performs no model calls or artifact reads.
    Optional provenance records the frozen fit; computed calibration facts take
    precedence and bind the supplied rows for subsequent paired inference.
    """
    if training_environment not in ENVIRONMENTS:
        raise ValueError("Name the calibration's home training environment")
    ids, groups, scores = _alarm_paths(
        probability_rows, assessment=True, sort_families=True
    )
    threshold, rank = _threshold(scores[:, STATES.index("N")].max(axis=1))
    audit = {
        **({} if provenance is None else provenance),
        "training_environment": training_environment,
        "threshold_environment": training_environment,
        "role": "tuning",
        "families": len(ids),
        "innovation_groups": len(set(groups)),
        "threshold": threshold,
        "threshold_rank": rank,
        "comparison": "strictly_greater_than",
        "window_sessions": WINDOW,
        "alpha": ALPHA,
        "calibration_rows_sha256": _alarm_digest(probability_rows),
        "sources": sorted(probability_rows.source_id.unique().tolist()),
        "foreign_threshold_calibration": False,
    }
    return {"rows": probability_rows, "threshold": threshold, "audit": audit}


def paired_alarm_summary(
    home_alarm_calibrations,
    assessment_by_training,
    *,
    draws=999,
    confidence=0.95,
    seed=2026120821,
):
    """Resample matched home calibrations and matched assessment groups separately.

    Point thresholds stay frozen across evaluation domains. Threshold uncertainty
    uses matched A/H HOME group occurrences, never foreign assessment N paths.
    Evaluation group occurrences are shared between fits and sampled independently
    of calibration. A/B/O/V siblings always stay together.
    Calibration draws with too few paths remain undefined for both fits and the
    paired contrast; they are neither redrawn nor discarded from the intervals.
    """
    if set(home_alarm_calibrations) != set(ENVIRONMENTS) or set(
        assessment_by_training
    ) != set(ENVIRONMENTS):
        raise ValueError("Supply both frozen home calibrations and both assessments")
    if (
        isinstance(draws, bool)
        or not isinstance(draws, (int, np.integer))
        or draws < 2
        or not 0 < confidence < 1
    ):
        raise ValueError("Declare bootstrap draws and confidence")
    calibration, assessment, thresholds = {}, {}, {}
    for training in ENVIRONMENTS:
        frozen = home_alarm_calibrations[training]
        if (
            frozen["audit"]["training_environment"] != training
            or frozen["audit"]["threshold_environment"] != training
        ):
            raise ValueError("Each cutoff must come from its training environment")
        if _alarm_digest(frozen["rows"]) != frozen["audit"]["calibration_rows_sha256"]:
            raise ValueError("Frozen home calibration rows changed")
        calibration[training] = _alarm_paths(
            frozen["rows"], assessment=True, sort_families=True
        )
        assessment[training] = _alarm_paths(
            assessment_by_training[training], assessment=True, sort_families=True
        )
        maxima = calibration[training][2][:, STATES.index("N")].max(axis=1)
        cutoff, _ = _threshold(maxima)
        if cutoff != frozen["threshold"] or cutoff != frozen["audit"]["threshold"]:
            raise ValueError("Frozen threshold differs from its original home N maxima")
        thresholds[training] = cutoff
    for role in (calibration, assessment):
        if not role["A"][0].equals(role["H"][0]) or not np.array_equal(
            role["A"][1], role["H"][1]
        ):
            raise ValueError(
                "A/H must retain identical family and innovation-group identities"
            )
    cal_ids, cal_groups, _ = calibration["A"]
    ids, groups, _ = assessment["A"]
    if set(cal_ids).intersection(ids) or set(cal_groups).intersection(groups):
        raise ValueError("Home calibration and assessment roles must be disjoint")

    cal_clusters, eval_clusters = _group_indices(cal_groups), _group_indices(groups)
    if min(len(cal_clusters), len(eval_clusters)) < 2:
        raise ValueError("Each inference role needs two independent innovation groups")

    per_family, point = [], {}
    for training in ENVIRONMENTS:
        alarm, delay = _alarms(assessment[training][2], thresholds[training])
        point[training] = np.stack([alarm.mean(axis=0), delay.mean(axis=0)], axis=1)
        rows = pd.MultiIndex.from_product(
            [ids, STATES], names=["family_id", "mechanism"]
        ).to_frame(index=False)
        per_family.append(
            rows.assign(
                innovation_group_id=np.repeat(groups, 4),
                training_environment=training,
                threshold=thresholds[training],
                alarm=alarm.ravel(),
                capped_delay=delay.ravel(),
            )
        )
    rng = np.random.default_rng(seed)
    estimates = np.full((draws, 2, 4, 2), np.nan)
    maxima = {
        training: calibration[training][2][:, STATES.index("N")].max(axis=1)
        for training in ENVIRONMENTS
    }
    for draw in range(draws):
        ci = _draw_groups(cal_clusters, rng)
        ei = _draw_groups(eval_clusters, rng)
        for j, training in enumerate(ENVIRONMENTS):
            cutoff, _ = _threshold(maxima[training][ci], allow_unavailable=True)
            if not np.isfinite(cutoff):
                continue
            alarm, delay = _alarms(assessment[training][2][ei], cutoff)
            estimates[draw, j, :, 0] = alarm.mean(axis=0)
            estimates[draw, j, :, 1] = delay.mean(axis=0)
    rows = []
    for training, sample, values in (
        ("A", estimates[:, 0], point["A"]),
        ("H", estimates[:, 1], point["H"]),
        ("H-A", estimates[:, 1] - estimates[:, 0], point["H"] - point["A"]),
    ):
        lower, upper, finite = _interval_limits(sample, confidence)
        for i, state in enumerate(STATES):
            for k, metric in enumerate(("alarm_rate", "mean_capped_delay")):
                rows.append(
                    dict(
                        training_environment=training,
                        mechanism=state,
                        metric=metric,
                        estimate=values[i, k],
                        lower=lower[i, k],
                        upper=upper[i, k],
                        confidence=confidence,
                        draws=draws,
                        seed=seed,
                        finite_draws=finite,
                        unavailable_threshold_draws=draws - finite,
                        status=(
                            "available"
                            if finite == draws
                            else "undefined_bootstrap_draws"
                        ),
                        families=len(ids),
                        favorable_difference=(
                            "positive"
                            if (state == "B") == (metric == "alarm_rate")
                            else "negative"
                        ),
                    )
                )
    return {
        "per_family": pd.concat(per_family, ignore_index=True),
        "intervals": pd.DataFrame(rows),
    }
