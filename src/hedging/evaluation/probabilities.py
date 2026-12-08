"""Keyed probability diagnostics on a declared simulation population."""

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS

__all__ = ["probability_diagnostics"]

STATES = tuple(MECHANISMS)


def _probability_values(frame):
    values = frame.loc[:, STATES].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError("Every scored row needs four finite normalized probabilities")
    return values


def probability_diagnostics(raw, calibrated, truth, *, keys=None):
    """Score matched development rows, with equal class mass unless weights supplied.

    Pass an optional nonnegative ``effective_weight`` column in truth to retain
    an already declared evaluation population. Brier is the sum across four
    classes. True-state zero probabilities are counted and floored only at the
    smallest positive normal float for numerical log-loss reporting.
    """
    if keys is None:
        options = (
            ["series_id", "session"],
            ["series_id", "signal_session"],
            ["family_id", "mechanism", "offset"],
        )
        keys = next(
            (
                key
                for key in options
                if all(set(key).issubset(x) for x in (raw, calibrated, truth))
            ),
            None,
        )
    if not keys or "mechanism" not in truth:
        raise ValueError("Supply explicit matching keys and true simulation mechanisms")
    keys = list(keys)
    for frame in (raw, calibrated, truth):
        if (
            not frame.columns.is_unique
            or not set(keys).issubset(frame)
            or frame[keys].isna().any().any()
            or frame.duplicated(keys).any()
        ):
            raise ValueError("Probability diagnostics require unique complete keys")
    if truth.empty or set(truth.mechanism) != set(STATES):
        raise ValueError(
            "The declared four-class diagnostic population needs all states"
        )
    expected = pd.MultiIndex.from_frame(truth[keys])
    base = truth.reset_index(drop=True).copy()
    if "effective_weight" in base:
        weights = base.effective_weight.to_numpy(dtype=float)
    else:
        counts = base.groupby("mechanism").mechanism.transform("size")
        weights = 1 / (len(STATES) * counts.to_numpy(dtype=float))
    if not np.isfinite(weights).all() or (weights < 0).any() or not weights.sum() > 0:
        raise ValueError("Probability diagnostics require finite nonnegative weights")
    weights = weights / weights.sum()
    target = np.column_stack([base.mechanism.eq(state) for state in STATES])
    rows, summary = [], []
    for stage, frame in (("raw", raw), ("calibrated", calibrated)):
        indexed = frame.set_index(keys)
        if len(indexed) != len(expected) or not expected.isin(indexed.index).all():
            raise ValueError("Raw, calibrated and truth keys must match exactly")
        matched = indexed.reindex(expected).reset_index()
        if "mechanism" in matched and not matched.mechanism.eq(base.mechanism).all():
            raise ValueError("Probability and supervision mechanisms disagree")
        values = _probability_values(matched)
        assigned = values[target]
        scored = base[keys].copy()
        scored["mechanism"] = base.mechanism
        scored["stage"] = stage
        scored["effective_weight"] = weights
        scored["zero_true_probability"] = assigned == 0
        scored["log_loss"] = -np.log(np.maximum(assigned, np.finfo(float).tiny))
        scored["brier"] = ((values - target) ** 2).sum(axis=1)
        rows.append(scored)
        for state in ("all", *STATES):
            use = (
                np.ones(len(base), dtype=bool)
                if state == "all"
                else base.mechanism.eq(state).to_numpy()
            )
            w = weights[use]
            if not w.sum() > 0:
                raise ValueError("Every declared state needs positive scoring weight")
            summary.append(
                {
                    "stage": stage,
                    "mechanism": state,
                    "rows": int(use.sum()),
                    "log_loss": float(
                        np.average(scored.log_loss.to_numpy()[use], weights=w)
                    ),
                    "brier": float(np.average(scored.brier.to_numpy()[use], weights=w)),
                    "zero_true_probabilities": int(
                        scored.zero_true_probability.to_numpy()[use].sum()
                    ),
                }
            )
    return {
        "rows": pd.concat(rows, ignore_index=True),
        "summary": pd.DataFrame(summary),
    }
