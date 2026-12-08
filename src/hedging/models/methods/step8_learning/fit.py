"""Fit and select the simulation-trained bank before independent scoring."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from hedging.models.api import observable_matrix, probability_vector

from .estimators import (
    BOOST_ROUNDS,
    CLASS_GRID,
    DIRECT_GRID,
    EXPERT_GRID,
    fit_regression,
    raw_prob,
)
from .populations import (
    ScoringRows,
    align_weights,
    apply_temperature,
    cross_entropy,
    disjoint,
    identity_sets,
    measured_prior,
    predictor_columns,
    prior_rows,
    shift_prior,
    squared,
)


@dataclass
class GroupBank:
    columns: tuple
    training_prior: np.ndarray
    calibration_prior: np.ndarray
    target: np.ndarray
    classifiers: dict = field(default_factory=dict)
    experts: dict = field(default_factory=dict)
    direct: dict = field(default_factory=dict)
    temperatures: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    best_classifier: str = ""
    best_expert: str = ""
    fitted_classifiers: dict = field(default_factory=dict)
    fitted_experts: dict = field(default_factory=dict)
    calibrators: dict = field(default_factory=dict)

    def probabilities(self, name, x):
        raw = raw_prob(self.classifiers[name], x)
        calibrated = apply_temperature(raw, self.temperatures[name])
        return (
            raw,
            calibrated,
            shift_prior(calibrated, self.calibration_prior, self.target),
        )

    def expert_matrix(self, name, horizon, x):
        return np.column_stack(
            [head.predict(x) for head in self.experts[name][horizon]]
        )


def _fit_direct_heads(name, setting, train, x, target, seed, ridge_factory):
    heads = {}
    for h, level in train.outcomes.items():
        ready = np.isfinite(level)
        labels, weights = train.y[ready], train.weight[ready]
        y = (level - train.anchor)[ready]
        features = x[ready]
        effective = align_weights(labels, weights, target)
        # The higher-budget control matches four experts and four multiclass trees.
        budget = 8 * BOOST_ROUNDS if name == "gbdt_budget" else BOOST_ROUNDS
        heads[h] = fit_regression(
            name,
            setting,
            features,
            y,
            effective,
            seed,
            ridge_factory=ridge_factory,
            iterations=budget,
        )
    return heads


def _head_score(heads, kind, tune, x, target):
    scores = []
    for h, level in tune.outcomes.items():
        mask = np.isfinite(level)
        labels = tune.y[mask]
        weights = align_weights(labels, tune.weight[mask], target)
        if kind == "direct":
            correction = heads[h].predict(x[mask])
        else:
            correction = np.empty(mask.sum())
            for k, model in enumerate(heads[h]):
                selected = labels == k
                if selected.any():
                    correction[selected] = model.predict(x[mask][selected])
        scores.append(squared(level[mask] - tune.anchor[mask], correction, weights))
    return np.mean(scores)


def _fit_group(
    label, cols, train, tune, cal, target, seed, selection, priors, fixed, native
):
    train_x, tune_x, cal_x = (p.matrix(cols) for p in (train, tune, cal))
    source = measured_prior(train.y, train.weight)
    if min(source) <= 0:
        raise ValueError("Each training mechanism needs positive support")
    cal_weights = align_weights(cal.y, cal.weight, source)
    cal_prior = measured_prior(cal.y, cal_weights)
    if not np.allclose(cal_prior, source, rtol=1e-10, atol=0):
        raise ValueError("Class-only alignment failed to recover the training prior")
    bank = GroupBank(cols, source, cal_prior, target)
    tuning_weights = align_weights(tune.y, tune.weight, source)
    for stage, pop, weights in (
        ("training", train, train.weight),
        ("tuning_source_aligned", tune, tuning_weights),
        ("calibration_base", cal, cal.weight),
        ("calibration_effective", cal, cal_weights),
    ):
        mask = np.ones(len(pop.y), dtype=bool)
        priors.extend(prior_rows(label, stage, 0, pop, mask, weights))

    def choices(kind, grid):
        if fixed is None:
            return grid
        # Ablations keep the full model's winning methods and settings fixed.
        return {
            n: (v,)
            for (k, n), v in fixed.settings.items()
            if k == kind
            and (kind == "direct" or n in (fixed.best_classifier, fixed.best_expert))
        }

    def store_score(kind, name, setting, score):
        selection.append(
            dict(
                group=label,
                component=kind,
                model=name,
                setting=setting,
                tuning_loss=score,
                selection="tuning" if fixed is None else "fixed_full_choice",
            )
        )

    class_scores = {}
    for name, values in choices("classifier", CLASS_GRID).items():
        best = np.inf
        for setting in values:
            fitted_state, model = native.classifier(label, cols, name, setting, seed)
            score = cross_entropy(tune.y, raw_prob(model, tune_x), tuning_weights)
            store_score("classifier", name, setting, score)
            if score < best:
                best = score
                bank.classifiers[name] = model
                bank.fitted_classifiers[name] = fitted_state
                bank.settings["classifier", name] = setting
        class_scores[name] = best
        p = raw_prob(bank.classifiers[name], cal_x)
        result = minimize_scalar(
            lambda t: cross_entropy(cal.y, apply_temperature(p, t), cal_weights),
            method="bounded",
            bounds=(0.25, 4.0),
            options={"xatol": 1e-6},
        )
        if not result.success:
            raise ValueError("Temperature fit failed")
        bank.temperatures[name] = float(result.x)
        bank.calibrators[name] = native.calibrate(
            bank.fitted_classifiers[name], bank.temperatures[name]
        )
    bank.best_classifier = min(class_scores, key=class_scores.__getitem__)

    expert_scores = {}
    for kind, grid, dest in (
        ("expert", EXPERT_GRID, bank.experts),
        ("direct", {**DIRECT_GRID, "gbdt_budget": DIRECT_GRID["gbdt"]}, bank.direct),
    ):
        for name, settings in choices(kind, grid).items():
            best = np.inf
            for setting in settings:
                if kind == "expert":
                    fitted_experts, heads = native.experts(
                        label, cols, name, setting, seed
                    )
                else:
                    heads = _fit_direct_heads(
                        name,
                        setting,
                        train,
                        train_x,
                        target,
                        seed,
                        native.ridge_factory,
                    )
                score = _head_score(heads, kind, tune, tune_x, target)
                store_score(kind, name, setting, score)
                if score < best:
                    best = score
                    dest[name] = heads
                    if kind == "expert":
                        bank.fitted_experts[name] = fitted_experts
                    bank.settings[kind, name] = setting
            if kind == "expert":
                expert_scores[name] = best
    bank.best_expert = min(expert_scores, key=expert_scores.__getitem__)
    for h, levels in train.outcomes.items():
        keep = np.isfinite(levels)
        priors.extend(
            prior_rows(
                label, "direct_training_base", h, train, keep, train.weight[keep]
            )
        )
        priors.extend(
            prior_rows(
                label,
                "direct_training_effective",
                h,
                train,
                keep,
                align_weights(train.y[keep], train.weight[keep], target),
            )
        )
    return bank


@dataclass
class Step8Suite:
    groups: dict
    selection: pd.DataFrame
    priors: pd.DataFrame
    role_ids: tuple
    common_columns: tuple
    feature_spec_id: str
    experiment: object = None
    population_ids: dict = field(default_factory=dict)

    def predict(
        self,
        frame,
        group="full",
        all_models=False,
        *,
        classifier=None,
        expert=None,
        include_direct=True,
    ):
        """Predict causal levels on the supplied observable rows, preserving the index."""
        bank = self.groups[group]
        classifier = classifier or bank.best_classifier
        expert = expert or bank.best_expert
        direct = bank.direct if include_direct else {}
        x = observable_matrix(frame, bank.columns, feature_columns=self.common_columns)
        anchor = frame.beta_before.to_numpy(dtype=float)
        ready = np.isfinite(x).all(axis=1) & np.isfinite(anchor)
        columns = [f"p_{s}" for s in ("N", "O", "V", "B")]
        for h in (2, 3):
            columns.append(f"mixture_h{h}")
            columns.extend(f"direct_{name}_h{h}" for name in direct)
            if all_models:
                columns.extend(
                    f"mixture_{c}_{e}_h{h}"
                    for c in bank.classifiers
                    for e in bank.experts
                )
        output = np.full((len(frame), len(columns)), np.nan)
        if ready.any():
            features = x[ready]
            probs = {
                name: bank.probabilities(name, features)[-1]
                for name in (bank.classifiers if all_models else (classifier,))
            }
            data = list(probs[classifier].T)
            for h in (2, 3):
                matrices = {
                    name: bank.expert_matrix(name, h, features)
                    for name in (bank.experts if all_models else (expert,))
                }

                def mix(c, e):
                    return anchor[ready] + np.einsum("ij,ij->i", probs[c], matrices[e])

                data.append(mix(classifier, expert))
                data.extend(
                    anchor[ready] + heads[h].predict(features)
                    for heads in direct.values()
                )
                if all_models:
                    data.extend(
                        mix(c, e) for c in bank.classifiers for e in bank.experts
                    )
            output[ready] = np.column_stack(data)
        return pd.DataFrame(output, index=frame.index, columns=columns)

    def evaluate(self, test):
        from .scoring import evaluate_suite

        return evaluate_suite(self, test)


def fit_suite(
    training,
    tuning,
    calibration,
    *,
    feature_groups,
    target_prior,
    native,
    seed=2971,
    feature_spec_id="step8-fixed-market-development",
):
    """Fit on stocks and innovation families isolated by role; never accept test rows."""
    if "full" not in feature_groups:
        raise ValueError("Declare a full predictor group and named feature ablations")
    groups = {n: predictor_columns(c) for n, c in feature_groups.items()}
    full = groups["full"]
    if any(not set(c).issubset(full) for c in groups.values()):
        raise ValueError("Feature ablations must be subsets of the full schema")
    roles = (training, tuning, calibration)
    identities = tuple(identity_sets(f) for f in roles)
    disjoint(identities)
    train, tune, cal = (ScoringRows.from_frame(f, full) for f in roles)
    target = probability_vector(target_prior)
    selection, priors, banks = [], [], {}
    for group in ("full", *(n for n in groups if n != "full")):
        banks[group] = _fit_group(
            group,
            groups[group],
            train,
            tune,
            cal,
            target,
            seed,
            selection,
            priors,
            banks.get("full"),
            native,
        )
    return Step8Suite(
        banks,
        pd.DataFrame(selection),
        pd.DataFrame(priors),
        identities,
        full,
        feature_spec_id,
        native.experiment,
        native.population_ids,
    )
