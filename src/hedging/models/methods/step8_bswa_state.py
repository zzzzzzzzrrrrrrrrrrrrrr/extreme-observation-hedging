"""Frozen Step 8 candidates for a smoothed correction to the decision-close BSWA beta."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hedging.features import FEATURE_COLUMNS

# The fitted head declares its observable schema independently of the producer.
# The experiment binds this order to the frozen base+B/O feature specification.
B_PREDICTORS = (
    *FEATURE_COLUMNS,
    "abs_delta_beta_5",
    "abs_delta_beta_20",
    "ols_minus_bswa",
    "abs_product_sum_5",
    "abs_product_sum_20",
    "product_sign_agreement_5",
    "product_sign_agreement_20",
    "local_slope_abs_t_5",
    "local_slope_abs_t_20",
    "next_day_reversal_ratio",
)
NORMAL_PREDICTORS = (
    "bswa_beta",
    "beta_before",
    "beta_se_before",
    "ols_minus_bswa",
    "fast_minus_slow_beta",
)
OBSERVABLE_COLUMNS = ("series_id", "session", "bswa_beta", *B_PREDICTORS)
_CANDIDATES = tuple(
    f"v2_{kind}_overlay_h{h}" for kind in ("b", "normal") for h in (2, 3)
)
_SEED = 52940835


@dataclass
class BSWAHeads:
    """Horizon-specific fits and actual admitted training weight for each head."""

    b: dict
    normal: dict
    admission: dict


def fit_heads(training):
    """Estimate B's paired excess correction and the separate pooled normal correction.

    Inputs are the authorized ordinary, supervised training families. An N
    sibling is matched by family and signal session before numerical admission.
    The two regressions use the same decision-close BSWA anchor as inference.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if "role" in training and not training.role.eq("training").all():
        raise ValueError("The BSWA heads accept only the training role")
    frame = training
    if "variant" in frame:
        frame = frame.loc[frame.variant.eq("ordinary")]
    if "supervised" in frame:
        frame = frame.loc[frame.supervised.eq(True)]
    keys = ["family_id", "session"]
    weights = frame.base_weight.to_numpy(dtype=float)
    if (
        frame.empty
        or frame[keys].isna().any().any()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not frame.mechanism.isin(["N", "O", "V", "B"]).all()
    ):
        raise ValueError(
            "Require named mechanisms, family/session keys and usable base weights"
        )
    normal = frame.loc[frame.mechanism.isin(["N", "O", "V"])]
    b = frame.loc[frame.mechanism.eq("B")].set_index(keys, verify_integrity=True)
    n = normal.loc[normal.mechanism.eq("N")].set_index(keys, verify_integrity=True)
    if b.empty or not b.index.isin(n.index).all():
        raise ValueError(
            "Each B training signal requires its ordinary paired N at the same session"
        )
    n = n.reindex(b.index)
    b_x = b.loc[:, B_PREDICTORS].to_numpy(dtype=float)
    normal_x = normal.loc[:, NORMAL_PREDICTORS].to_numpy(dtype=float)
    bw, nw = (
        b.base_weight.to_numpy(dtype=float),
        normal.base_weight.to_numpy(dtype=float),
    )
    b_ready = np.isfinite(b_x).all(axis=1) & (bw > 0) & n.base_weight.gt(0).to_numpy()
    n_ready = np.isfinite(normal_x).all(axis=1) & (nw > 0)
    b_heads, normal_heads, admission = {}, {}, {}
    for h in (2, 3):
        outcome = f"true_beta_h{h}"
        increment = ((b[outcome] - b.bswa_beta) - (n[outcome] - n.bswa_beta)).to_numpy(
            dtype=float
        )
        base = (normal[outcome] - normal.bswa_beta).to_numpy(dtype=float)
        use_b = b_ready & np.isfinite(increment)
        use_n = n_ready & np.isfinite(base)
        if not use_b.any() or not use_n.any():
            raise ValueError(
                f"No eligible training support for a BSWA head at horizon {h}"
            )
        tree = HistGradientBoostingRegressor(
            max_iter=45,
            max_leaf_nodes=7,
            min_samples_leaf=50,
            learning_rate=0.08,
            early_stopping=False,
            random_state=_SEED,
        )
        tree.fit(b_x[use_b], increment[use_b], sample_weight=bw[use_b])
        pool = make_pipeline(
            StandardScaler(), Ridge(alpha=1.0, fit_intercept=True, solver="svd")
        )
        pool.fit(
            normal_x[use_n],
            base[use_n],
            standardscaler__sample_weight=nw[use_n],
            ridge__sample_weight=nw[use_n],
        )
        b_heads[h], normal_heads[h] = tree, pool
        admission[h] = dict(
            paired_b_rows=int(use_b.sum()),
            paired_b_weight=float(bw[use_b].sum()),
            pooled_normal_rows=int(use_n.sum()),
            pooled_normal_weight=float(nw[use_n].sum()),
        )
    return BSWAHeads(b_heads, normal_heads, admission)


def _smooth(raw, order, starts):
    """Half-adjust from zero at each path start and after any missing correction."""
    smooth = np.empty_like(raw)
    prev = np.zeros(raw.shape[1], dtype=float)
    for pos, start in zip(order, starts, strict=True):
        if start:
            prev.fill(0.0)
        prev = 0.5 * raw[pos] + 0.5 * prev
        smooth[pos] = prev
        prev[~np.isfinite(prev)] = 0.0
    return smooth


def predict_candidates(heads, observed_frame, p_b):
    """Produce two causal BSWA levels per horizon using externally calibrated P(B).

    Pass observable columns only. A supplied variant is an isolation key when a
    stress sibling shares a series ID. If it is omitted, series IDs must already
    identify complete, distinct histories. No mechanism identity is a predictor.
    """
    observed = observed_frame
    optional = {"variant"}
    unknown = set(observed) - set(OBSERVABLE_COLUMNS) - optional
    if unknown:
        raise ValueError(
            f"Pass only declared BSWA inference columns, unexpected: {sorted(unknown)}"
        )
    if isinstance(p_b, pd.Series) and not p_b.index.equals(observed.index):
        raise ValueError("B probabilities must be aligned to the input row order")
    probability = np.asarray(p_b, dtype=float)
    if probability.shape != (len(observed),) or np.any(
        np.isfinite(probability) & ((probability < 0) | (probability > 1))
    ):
        raise ValueError("B probabilities must be aligned scalar probabilities")
    keys = ["series_id", *(["variant"] if "variant" in observed else [])]
    group = observed[[*keys, "session"]].reset_index(drop=True)
    if group.isna().any().any() or group.duplicated().any():
        raise ValueError(
            "Each series/variant/session must identify one complete path row"
        )
    order = group.sort_values([*keys, "session"], kind="stable").index.to_numpy()
    starts = ~group.iloc[order].duplicated(keys).to_numpy()
    b_x = observed.loc[:, B_PREDICTORS].to_numpy(dtype=float)
    n_x = observed.loc[:, NORMAL_PREDICTORS].to_numpy(dtype=float)
    anchor = observed.bswa_beta.to_numpy(dtype=float)
    valid = (
        np.isfinite(b_x).all(axis=1) & np.isfinite(anchor) & np.isfinite(probability)
    )
    normal_valid = valid & np.isfinite(n_x).all(axis=1)
    raw = np.full((len(observed), 4), np.nan)
    for i, h in enumerate((2, 3)):
        if valid.any():
            raw[valid, i] = probability[valid] * heads.b[h].predict(b_x[valid])
        if normal_valid.any():
            raw[normal_valid, i + 2] = (
                heads.normal[h].predict(n_x[normal_valid]) + raw[normal_valid, i]
            )
    levels = anchor[:, None] + _smooth(raw, order, starts)
    return pd.DataFrame(levels, columns=_CANDIDATES, index=observed.index)
