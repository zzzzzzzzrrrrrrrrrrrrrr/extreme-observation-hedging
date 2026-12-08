"""Common-window held-out evaluation with explicit class and horizon populations."""

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS

from .populations import (
    ScoringRows,
    align_weights,
    cross_entropy,
    disjoint,
    identity_sets,
    prior_rows,
    squared,
)


def _classification_tables(
    report, bins, *, group, model, stage, population, p, weights
):
    # Importance weights are frozen on the complete comparison population.
    # Conditioning on an extreme subsequently changes the class mix legitimately.
    y = population.y
    for subset, mask in (
        ("all", np.ones(len(y), dtype=bool)),
        ("extreme", population.extreme),
    ):
        keep = mask & (weights > 0)
        if not keep.any():
            continue
        labels, prob, w = y[keep], p[keep], weights[keep]
        one_hot = np.eye(4)[labels]
        pred = prob.argmax(axis=1)
        info = dict(group=group, model=model, stage=stage, subset=subset)
        class_errors = []
        for k, state in enumerate(MECHANISMS):
            membership = np.minimum((10 * prob[:, k]).astype(int), 9)
            err = 0.0
            for b in range(10):
                inside = membership == b
                if not inside.any():
                    continue
                mass = w[inside].sum()
                mean_p = np.average(prob[inside, k], weights=w[inside])
                rate = np.average(labels[inside] == k, weights=w[inside])
                err += mass * abs(mean_p - rate) / w.sum()
                bins.append(
                    dict(
                        **info,
                        mechanism=state,
                        bin=b,
                        n=int(inside.sum()),
                        weight=mass,
                        mean_probability=mean_p,
                        observed_frequency=rate,
                    )
                )
            class_errors.append(err)
        recalls = {
            f"recall_{s}": np.average(pred[labels == k] == k, weights=w[labels == k])
            if (labels == k).any()
            else np.nan
            for k, s in enumerate(MECHANISMS)
        }
        report.append(
            dict(
                **info,
                n=len(labels),
                families=population.frame.loc[keep, "family_id"].nunique(),
                log_loss=cross_entropy(labels, prob, w),
                brier=np.average(((prob - one_hot) ** 2).sum(axis=1), weights=w),
                ece_macro=np.mean(class_errors),
                accuracy=np.average(pred == labels, weights=w),
                **recalls,
            )
        )


def evaluate_suite(suite, test):
    """Score frozen candidates; the returned table does not select a strategy."""
    disjoint((*suite.role_ids, identity_sets(test)))
    pop = ScoringRows.from_frame(test, suite.common_columns)
    scores, bins, regressions, experts, priors = [], [], [], [], []
    for group, bank in suite.groups.items():
        x = pop.matrix(bank.columns)
        support = np.ones(len(x), dtype=bool)
        stage_weights = {
            name: align_weights(pop.y, pop.weight, source)
            for name, source in (
                ("source", bank.calibration_prior),
                ("target", bank.target),
            )
        }
        for name, weights in stage_weights.items():
            priors.extend(
                prior_rows(group, f"test_{name}_classifier", 0, pop, support, weights)
            )
        for name in bank.classifiers:
            raw, cal, adjusted = bank.probabilities(name, x)
            for stage, prob, w in (
                ("raw", raw, stage_weights["source"]),
                ("calibrated", cal, stage_weights["source"]),
                ("target_adjusted", adjusted, stage_weights["target"]),
            ):
                _classification_tables(
                    scores,
                    bins,
                    group=group,
                    model=name,
                    stage=stage,
                    population=pop,
                    p=prob,
                    weights=w,
                )
        pred = suite.predict(pop.frame, group=group, all_models=True)
        for h, truth in pop.outcomes.items():
            keep = np.isfinite(truth)
            weights = align_weights(pop.y[keep], pop.weight[keep], bank.target)
            priors.extend(
                prior_rows(group, "test_horizon_base", h, pop, keep, pop.weight[keep])
            )
            priors.extend(
                prior_rows(group, "test_horizon_effective", h, pop, keep, weights)
            )
            for name in bank.experts:
                matrix = bank.expert_matrix(name, h, x)
                for k, state in enumerate(MECHANISMS):
                    members = keep & (pop.y == k)
                    if not members.any():
                        continue
                    error = matrix[members, k] + pop.anchor[members] - truth[members]
                    experts.append(
                        dict(
                            group=group,
                            model=name,
                            mechanism=state,
                            horizon=h,
                            n=int(members.sum()),
                            beta_mse=squared(error, 0, pop.weight[members]),
                            bias=np.average(error, weights=pop.weight[members]),
                        )
                    )
            for col in pred:
                if not col.endswith(f"_h{h}"):
                    continue
                method = col.removesuffix(f"_h{h}")
                estimate = pred[col].to_numpy()[keep]
                for subset, mask in (
                    ("all", np.ones(keep.sum(), dtype=bool)),
                    ("extreme", pop.extreme[keep]),
                ):
                    if weights[mask].sum() == 0:
                        continue
                    regressions.append(
                        dict(
                            group=group,
                            method=method,
                            horizon=h,
                            subset=subset,
                            n=int(mask.sum()),
                            beta_mse=squared(
                                truth[keep][mask], estimate[mask], weights[mask]
                            ),
                        )
                    )
    beta = pd.DataFrame(regressions)
    baseline = beta[beta.group.eq("full") & beta.method.eq("mixture")][
        ["horizon", "subset", "beta_mse"]
    ]
    ablation = beta[beta.method.eq("mixture")].merge(
        baseline.rename(columns={"beta_mse": "full_beta_mse"}),
        on=["horizon", "subset"],
        validate="many_to_one",
    )
    ablation["mse_minus_full"] = ablation.beta_mse - ablation.full_beta_mse
    classification = pd.DataFrame(scores)
    winners = {name: bank.best_classifier for name, bank in suite.groups.items()}
    scored = classification.loc[
        classification.stage.eq("target_adjusted")
        & classification.model.eq(classification.group.map(winners)),
        ["group", "subset", "log_loss", "brier", "ece_macro"],
    ]
    full_scores = scored.loc[scored.group.eq("full")].drop(columns="group")
    scored = scored.merge(
        full_scores, on="subset", suffixes=("", "_full"), validate="many_to_one"
    )
    for metric in ("log_loss", "brier", "ece_macro"):
        scored[f"{metric}_minus_full"] = scored[metric] - scored[f"{metric}_full"]
    ablation = ablation.merge(scored, on=["group", "subset"], validate="many_to_one")
    return {
        "classifiers": classification,
        "reliability": pd.DataFrame(bins),
        "experts": pd.DataFrame(experts),
        "beta_models": beta,
        "ablations": ablation,
        "priors": pd.concat([suite.priors, pd.DataFrame(priors)], ignore_index=True),
        "tuning": suite.selection.copy(),
    }
