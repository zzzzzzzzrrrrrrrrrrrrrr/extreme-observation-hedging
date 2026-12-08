"""Observable matrix admission, role isolation and prior-weighted populations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.features import validate_feature_columns
from hedging.models.api import observable_matrix
from hedging.models.api.probabilities import normalize_log_scores

IDENTITIES = ("stock_id", "family_id", "innovation_group_id")
SUPERVISION = ("true_beta_h2", "true_beta_h3", "base_weight")


def predictor_columns(names):
    return validate_feature_columns(
        names, reserved=(*IDENTITIES, *SUPERVISION, "onset", "age", "role", "stress")
    )


def identity_sets(frame):
    if frame.empty or frame[list(IDENTITIES)].isna().any().any():
        raise ValueError(
            "Each simulation role requires nonmissing stock, family and innovation identity"
        )
    return {k: frozenset(frame[k]) for k in IDENTITIES}


def disjoint(sets):
    for key in IDENTITIES:
        seen = set()
        for group in sets:
            if seen.intersection(group[key]):
                raise ValueError(f"Simulation roles overlap on {key}")
            seen.update(group[key])


@dataclass
class ScoringRows:
    frame: pd.DataFrame
    y: np.ndarray
    weight: np.ndarray
    anchor: np.ndarray
    outcomes: dict
    extreme: np.ndarray

    @classmethod
    def from_frame(cls, frame, common_features):
        weights = frame.base_weight.to_numpy(dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Simulation base weights must be finite and nonnegative")
        if not frame.mechanism.isin(MECHANISMS).all():
            raise ValueError("Only frozen N/O/V/B path labels may supervise Step 8")
        x = observable_matrix(frame, common_features, feature_columns=common_features)
        keep = (
            np.isfinite(x).all(axis=1)
            & (weights > 0)
            & np.isfinite(frame.beta_before.to_numpy(dtype=float))
        )
        admitted = frame.loc[keep]
        if not admitted.is_extreme.isin([True, False]).all():
            raise ValueError("Every admitted signal needs its observable extreme flag")
        return cls(
            admitted,
            pd.Categorical(admitted.mechanism, categories=MECHANISMS).codes.astype(int),
            weights[keep],
            admitted.beta_before.to_numpy(dtype=float),
            {h: admitted[f"true_beta_h{h}"].to_numpy(dtype=float) for h in (2, 3)},
            admitted.is_extreme.to_numpy(dtype=bool),
        )

    def matrix(self, columns):
        return np.ascontiguousarray(
            observable_matrix(self.frame, columns, feature_columns=columns)
        )


def measured_prior(y, weights):
    counts = np.bincount(y, weights=weights, minlength=len(MECHANISMS))
    if counts.sum() <= 0:
        raise ValueError("Cannot measure prior on empty weighted sample")
    return counts / counts.sum()


def align_weights(y, weights, target):
    prior = measured_prior(y, weights)
    if np.any((target > 0) & (prior == 0)):
        raise ValueError(
            "Positive target prior lacks class support in this role or horizon"
        )
    return weights * target[y] / prior[y]


def apply_temperature(raw, temperature):
    return normalize_log_scores(np.log(raw), temperature)


def shift_prior(calibrated, effective_source, target):
    """Saerens, Latinne and Decaestecker (2002), Eq. 4, with a specified target."""
    if np.any((effective_source == 0) & (target > 0)):
        raise ValueError("Positive target prior outside source support")
    ratio = np.divide(
        target, effective_source, out=np.zeros_like(target), where=effective_source > 0
    )
    shifted = calibrated * ratio
    norm = shifted.sum(axis=1, keepdims=True)
    return np.divide(shifted, norm, out=np.full_like(shifted, np.nan), where=norm > 0)


def prior_rows(group, stage, horizon, pop, mask, weights):
    labels = pop.y[mask]
    priors = measured_prior(labels, weights)
    return [
        dict(
            group=group,
            population=stage,
            horizon=horizon,
            mechanism=s,
            prior=priors[i],
            n=int((labels == i).sum()),
            weight=weights[labels == i].sum(),
        )
        for i, s in enumerate(MECHANISMS)
    ]


def squared(y, prediction, weights):
    return np.average((prediction - y) ** 2, weights=weights)


def cross_entropy(y, p, weights):
    return np.average(
        -np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)), weights=weights
    )
