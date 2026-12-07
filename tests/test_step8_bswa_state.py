"""Paired true-beta supervision, smoothing, and strict forward information boundaries."""

import numpy as np
import pandas as pd
import pytest

from hedging.models.methods.step8_bswa_state import (
    OBSERVABLE_COLUMNS,
    fit_heads,
    predict_candidates,
)


def fixture_frame():
    # Common BSWA error is material and varies in both paths: a B-only fit to
    # beta_true minus BSWA would produce a different number from its paired increment.
    rows = []
    dates = pd.bdate_range("2008-01-01", periods=30)
    for s in "NOBV":
        for j in range(120):
            drift = 0.4 + 0.05 * (j % 3)
            jump = 2.0 if s == "B" else 0.0
            bswa = 0.8 + 0.1 * (s == "B") + 0.01 * (j % 4)
            row = dict.fromkeys(OBSERVABLE_COLUMNS, 0.0)
            row.update(
                series_id=s,
                family_id=f"f{j // 30}",
                session=dates[j % 30],
                bswa_beta=bswa,
                beta_before=j % 3,
                mechanism=s,
                variant="ordinary",
                base_weight=1.0 + j % 2,
                true_beta_h2=bswa + drift + jump,
                true_beta_h3=bswa + drift - jump,
                supervised=True,
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_pair_subtracts_ordinary_counterfactual_for_each_horizon_and_normal_keeps_base_weight():

    f = fixture_frame().sample(frac=1, random_state=7).reset_index(drop=True)
    # A stress observation must not change the matching N or pooled normal head.
    stress = f[f.mechanism == "N"].assign(variant="Vx2", true_beta_h2=1e4)
    extra = f[f.mechanism == "B"].assign(supervised=False, true_beta_h2=1e5)
    heads = fit_heads(pd.concat([f, stress, extra], ignore_index=True))
    from hedging.models.methods.step8_bswa_state import B_PREDICTORS, NORMAL_PREDICTORS

    b = f[f.mechanism == "B"].iloc[:5]
    for sign, h in [(1, 2), (-1, 3)]:
        np.testing.assert_allclose(
            heads.b[h].predict(b.loc[:, B_PREDICTORS].to_numpy()), 2 * sign, atol=1e-12
        )
    # Independent weighted closed-form Ridge solution in the standardized coordinates.
    normal = f[f.mechanism != "B"]
    x = normal.loc[:, NORMAL_PREDICTORS].to_numpy()
    y = (normal.true_beta_h2 - normal.bswa_beta).to_numpy()
    w = normal.base_weight.to_numpy()
    mean = np.average(x, weights=w, axis=0)
    sd = np.sqrt(np.average((x - mean) ** 2, weights=w, axis=0))
    z = (x - mean) / np.where(sd > 1e-10, sd, 1.0)
    mean_y = np.average(y, weights=w)
    coef = np.linalg.solve((z.T * w) @ z + np.eye(z.shape[1]), (z.T * w) @ (y - mean_y))
    zn = (b.loc[:, NORMAL_PREDICTORS].to_numpy() - mean) / np.where(sd > 1e-10, sd, 1.0)
    np.testing.assert_allclose(
        heads.normal[2].predict(b.loc[:, NORMAL_PREDICTORS].to_numpy()),
        mean_y + zn @ coef,
        atol=1e-10,
    )
    assert heads.admission[2]["paired_b_rows"] == 120
    assert heads.admission[2]["pooled_normal_rows"] == 360
    # No silently matched earlier/later N date, duplicated counterpart, or stress overlap.
    keep = ~(
        (f.mechanism == "N")
        & (f.family_id == "f0")
        & (f.session == pd.Timestamp("2008-01-01"))
    )
    with pytest.raises(ValueError, match="paired N"):
        fit_heads(f[keep])


class ConstantHead:
    def __init__(self, constant):
        self.constant = constant

    def predict(self, x):
        return np.full(len(x), self.constant)


def test_filter_is_causal_resets_after_missing_and_isolates_stress_siblings():
    from hedging.models.methods.step8_bswa_state import BSWAHeads

    heads = BSWAHeads(
        {2: ConstantHead(2), 3: ConstantHead(-2)},
        {2: ConstantHead(0.4), 3: ConstantHead(0.4)},
        {},
    )
    days = pd.bdate_range("2008-01-02", periods=4)
    source = pd.DataFrame(0.0, index=np.arange(8), columns=OBSERVABLE_COLUMNS)
    source["series_id"] = "shared"
    source["session"] = list(days) * 2
    source["variant"] = np.repeat(["ordinary", "Vx2"], 4)
    source["bswa_beta"] = [1, 2, 3, 3, 1, 1, 1, 1]
    p_b = pd.Series([0.5, 0.5, np.nan, 0.5, 0, 0, 0, 0], index=source.index)
    shuffled = source.sample(frac=1, random_state=3)
    pred = predict_candidates(heads, shuffled, p_b.loc[shuffled.index]).sort_index()
    np.testing.assert_allclose(
        pred.v2_b_overlay_h2, [1.5, 2.75, np.nan, 3.5, 1, 1, 1, 1], equal_nan=True
    )
    np.testing.assert_allclose(
        pred.v2_normal_overlay_h2,
        [1.7, 3.05, np.nan, 3.7, 1.2, 1.3, 1.35, 1.375],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        pred.v2_b_overlay_h3, [0.5, 1.25, np.nan, 2.5, 1, 1, 1, 1], equal_nan=True
    )
    prefix = source[source.session <= days[1]]
    pd.testing.assert_frame_equal(
        predict_candidates(heads, prefix, p_b.loc[prefix.index]), pred.loc[prefix.index]
    )
    with pytest.raises(ValueError, match="only declared"):
        predict_candidates(heads, source.assign(mechanism="B"), p_b)
    with pytest.raises(ValueError, match="aligned"):
        predict_candidates(heads, source, p_b.iloc[::-1])
    with pytest.raises(ValueError, match="one complete path"):
        predict_candidates(heads, source.drop(columns="variant"), p_b)
