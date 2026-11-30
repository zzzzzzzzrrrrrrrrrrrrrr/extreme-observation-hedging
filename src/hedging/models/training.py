"""Admit one frozen simulation role to fitting, calibration or evaluation."""

from dataclasses import dataclass
import hashlib
from numbers import Real

import numpy as np
import pandas as pd

from hedging.reference import FEATURE_COLUMNS
from hedging.samples import SPLIT_NAMES, verify_sample_delivery
from .contracts import Experiment, Signals, observable_matrix

__all__ = ["TrainingPopulation", "prepare_population"]


def _digest(role, experiment, features, targets, audit, weights):
    keys = ["series_id", "session"]
    if not (
        features[keys].equals(targets[keys])
        and features[keys].equals(audit[keys])
        and features.index.equals(weights.index)
        and not features.duplicated(keys).any()
    ):
        raise ValueError("Signal, target, audit and weight rows must stay aligned")
    order = audit.sort_values(keys).index
    digest = hashlib.sha256(repr((role, experiment)).encode())
    for frame in (audit, features, targets, weights.to_frame("base_weight")):
        ordered = frame.loc[order, sorted(frame.columns)]
        digest.update(repr(tuple(ordered.columns)).encode())
        digest.update(
            pd.util.hash_pandas_object(ordered, index=False)
            .to_numpy(dtype="<u8")
            .tobytes()
        )
    return digest.hexdigest()


@dataclass(frozen=True)
class TrainingPopulation:
    """Prepared by prepare_population; keys and weights are aligned independently of row order."""

    role: str
    experiment: Experiment
    features: pd.DataFrame
    targets: pd.DataFrame
    weights: pd.Series
    audit: pd.DataFrame
    population_id: str
    _signals: tuple[Signals, ...]

    def signals(self):
        """Independent observable inputs on their original source and clock."""
        return self._signals

    def verify(self):
        """Catch edits to keys, weights, targets or predictors made after admission."""
        if (
            self.features.attrs
            or self.targets.attrs
            or self.audit.attrs
            or _digest(
                self.role,
                self.experiment,
                self.features,
                self.targets,
                self.audit,
                self.weights,
            )
            != self.population_id
        ):
            raise ValueError("The verified training population changed after delivery")


def prepare_population(
    batches, *, plan, experiment, role, windows, weights, path_ids=None
):
    """Verify explicit sample windows, then admit only the requested role and DGP.

    Provide one scalar base weight or a fully keyed Series indexed by (series_id,
    session). A sample subset is explicit; accidentally omitting a batch fails.
    """
    if role not in SPLIT_NAMES or experiment.plan_id != plan.plan_id:
        raise ValueError("Role or frozen sample plan differs from the experiment")
    allowed = {
        sid
        for sid, p in plan.paths.items()
        if (p.dgp_id, p.dgp_version) == (experiment.dgp_id, experiment.dgp_version)
        and plan.family_splits[p.family_id] == role
    }
    ids = list(allowed) if path_ids is None else list(path_ids)
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= allowed:
        raise ValueError("Requested paths must belong to the declared DGP and role")
    batches = tuple(batches)
    verify_sample_delivery(
        batches,
        plan=plan,
        windows=windows,
        feature_spec_id=experiment.feature_spec_id,
        feature_columns=FEATURE_COLUMNS,
        path_ids=ids,
    )
    inputs, targets, audits = [], [], []
    for batch in batches:
        first = plan.paths[batch.path_ids[0]]
        clock = plan.calendars[first.clock_id]
        # Check target metadata against the independent clock and permitted cutoff on delivery.
        x = batch.features.reset_index(drop=True)
        y = batch.targets.reset_index(drop=True)
        stamps = dict(
            generation_id=batch.generation_id,
            dgp_id=batch.dgp_id,
            dgp_version=batch.dgp_version,
            feature_spec_id=batch.feature_spec_id,
            clock_id=clock.clock_id,
        )
        for frame in (x, y):
            if any(
                frame.attrs.get(key, value) != value for key, value in stamps.items()
            ):
                raise ValueError("Frame provenance differs from the verified batch")
        for name in (
            "class_available",
            "reference_available",
            "beta_available_2",
            "beta_available_3",
        ):
            if not pd.api.types.is_bool_dtype(y[name]) or y[name].isna().any():
                raise ValueError(
                    "Supervision availability flags require known boolean values"
                )
        observable_matrix(x, FEATURE_COLUMNS)
        if not y.split.eq(role).all() or not np.array_equal(
            x.beta_before.to_numpy(dtype=float, na_value=np.nan),
            y.beta_before.to_numpy(dtype=float, na_value=np.nan),
            equal_nan=True,
        ):
            raise ValueError(
                "Sample role or signal reference differs between delivered tables"
            )
        positions = clock.sessions.get_indexer(x.session)
        life_end = y.series_id.map(
            {
                sid: clock.position(plan.paths[sid].last_session)
                for sid in batch.path_ids
            }
        )
        cutoff = clock.position(batch.last_target)
        for h in (2, 3):
            actual = y[f"target_session_{h}"]
            pos = positions + h
            on_clock = pos < len(clock.sessions)
            if not np.array_equal(actual.notna(), on_clock) or not np.array_equal(
                actual[on_clock], clock.sessions.take(pos[on_clock])
            ):
                raise ValueError(
                    "Delivered target session disagrees with forecast horizon"
                )
            beta = y[f"future_beta_{h}"].to_numpy(dtype=float, na_value=np.nan)
            available = y[f"beta_available_{h}"]
            eligible = on_clock & (pos <= cutoff) & (pos <= life_end)
            if (
                np.isinf(beta).any()
                or not np.array_equal(np.isfinite(beta), available)
                or (available & ~eligible).any()
            ):
                raise ValueError(
                    "Future beta availability exceeds the permitted target window"
                )
        if not np.array_equal(y.reference_available, x.beta_before.notna()):
            raise ValueError("Reference availability disagrees with the observed beta")
        features = x.copy()
        features.attrs.update(
            generation_id=batch.generation_id,
            dgp_id=batch.dgp_id,
            dgp_version=batch.dgp_version,
        )
        inputs.append(
            Signals(features, clock, batch.generation_id, experiment.feature_spec_id)
        )
        y = y.copy()
        y.attrs.clear()
        targets.append(y)
        audits.append(
            y[["series_id", "session", "family_id"]].assign(
                generation_id=batch.generation_id,
                clock_id=clock.clock_id,
                first_signal=batch.first_signal,
                last_signal=batch.last_signal,
                last_target=batch.last_target,
            )
        )
    x = pd.concat([s.rows for s in inputs], ignore_index=True)
    x.attrs.clear()
    y = pd.concat(targets, ignore_index=True)
    audit = pd.concat(audits, ignore_index=True)
    keys = pd.MultiIndex.from_frame(x[["series_id", "session"]])
    if isinstance(weights, Real) and not isinstance(weights, (bool, np.bool_)):
        values = np.full(len(x), float(weights))
    elif (
        isinstance(weights, pd.Series)
        and weights.index.names == keys.names
        and weights.index.is_unique
        and len(weights) == len(keys)
        and keys.isin(weights.index).all()
    ):
        values = weights.reindex(keys).to_numpy(dtype=float, na_value=np.nan)
    else:
        raise ValueError(
            "Supply a scalar or exactly one keyed base weight per admitted signal"
        )
    if not np.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
        raise ValueError(
            "Base weights must have finite nonnegative masses and positive total support"
        )
    weights = pd.Series(values, name="base_weight")
    digest = _digest(role, experiment, x, y, audit, weights)
    return TrainingPopulation(
        role, experiment, x, y, weights, audit, digest, tuple(inputs)
    )
