"""Hand-calculated oracles for the locked directional BSWA hedge and null calibration."""

import numpy as np
import pandas as pd
import pytest

from hedging.models.methods.step8_directional import (
    calibrate_null,
    predict_directional,
    proposal_table,
)


def observed(raw2, raw3, variant="ordinary"):
    # Encode the literal v2 recursion while the BSWA level moves across days.
    f = pd.DataFrame(
        {
            "series_id": "stock",
            "variant": variant,
            "session": pd.bdate_range("2008-02-01", periods=len(raw2)),
        }
    )
    for h, raw in [(2, raw2), (3, raw3)]:
        prev = 0.0
        baseline = np.arange(len(raw)) * 0.125 + 0.75
        levels = []
        for b, r in zip(baseline, raw, strict=True):
            if np.isfinite(r):
                prev = (prev + r) / 2
                levels.append(b + prev)
            else:
                prev = 0.0
                levels.append(np.nan)
        f[f"bswa_h{h}"] = baseline
        f[f"v2_b_overlay_h{h}"] = levels
    return f


def test_commits_only_after_directional_agreement_and_resets_independently():
    raw2 = [2.0, 4.0, -2.0, -4.0, np.nan, 3.0, 3.0]
    raw3 = [-2.0, -2.0, np.nan, 4.0, 2.0, 0.0, 2.0]
    df = observed(raw2, raw3)
    p = proposal_table(df, 0.5)
    np.testing.assert_allclose(p.raw_h2, raw2, equal_nan=True)
    np.testing.assert_allclose(p.raw_h3, raw3, equal_nan=True)
    np.testing.assert_allclose(
        p.confirmed_h2, [0, 1, 0, -1, np.nan, 0, 1.5], equal_nan=True
    )
    np.testing.assert_array_equal(
        p.pair_ready_h2, [False, True, True, True, False, False, True]
    )
    np.testing.assert_array_equal(
        p.pair_ready_h3, [False, True, False, False, True, True, True]
    )
    result = predict_directional(df, 0.5, {2: 0.5, 3: 2})
    np.testing.assert_allclose(
        result.v3_confirm_h2 - df.bswa_h2,
        [0, 0.5, 0.25, -0.375, np.nan, 0, 0.75],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result.v3_null_h2 - df.bswa_h2,
        [0, 0.25, 0.125, -0.1875, np.nan, 0, 0.5],
        equal_nan=True,
    )
    # h3's two-close correction equals its radius on day 4; ties should never activate.
    np.testing.assert_allclose(
        result.v3_null_h3 - df.bswa_h3, [0, 0, np.nan, 0, 0, 0, 0], equal_nan=True
    )


def test_variants_sign_mirror_permutation_and_information_boundary():
    raw = np.array([1.0, 2.0, 2.0, -2.0, -3.0])
    a = observed(raw, raw)
    b = observed(-raw, -raw, "Vx2")
    f = pd.concat([a, b], ignore_index=True)
    shuffled = f.sample(frac=1, random_state=23)
    q = {2: 0.25, 3: 0.25}
    both = predict_directional(shuffled, 0.5, q).sort_index()
    separate = predict_directional(a, 0.5, q)
    np.testing.assert_allclose(both.iloc[: len(a)], separate)
    np.testing.assert_allclose(
        both.iloc[len(a) :].to_numpy() + separate.to_numpy(),
        np.broadcast_to((2 * a.bswa_h2.to_numpy())[:, None], separate.shape),
    )
    df = a.iloc[:3]
    pd.testing.assert_frame_equal(predict_directional(df, 0.5, q), separate.iloc[:3])
    with pytest.raises(ValueError, match="observable"):
        predict_directional(a.assign(mechanism="B"), 0.5, q)
    with pytest.raises(ValueError, match="session"):
        predict_directional(f.drop(columns="variant"), 0.5, q)


def test_weighted_null_left_quantile_ties_and_horizon_specific_eligibility():
    rows = []
    for mech, vals, weights in [
        ("N", [0, 1, 10], [8, 1, 1]),
        ("O", [1], [1000]),
        ("V", [2, 10], [4, 1]),
    ]:
        for value, w in zip(vals, weights, strict=True):
            rows.append(
                dict(
                    mechanism=mech,
                    base_weight=w,
                    variant="ordinary",
                    role="calibration",
                    supervised=True,
                    pair_ready_h2=True,
                    pair_ready_h3=True,
                    confirmed_h2=value,
                    confirmed_h3=-value * 2,
                )
            )
    base = pd.DataFrame(rows)
    ignored = base.assign(confirmed_h2=1e6, confirmed_h3=1e6, base_weight=1e6)
    f = pd.concat(
        [
            base,
            ignored.assign(variant="Vx2"),
            ignored.assign(mechanism="B"),
            ignored.assign(supervised=False),
            ignored.assign(pair_ready_h2=False, pair_ready_h3=False),
        ],
        ignore_index=True,
    )
    q, audit = calibrate_null(f.sample(frac=1, random_state=71))
    assert q == {2: 2, 3: 4}
    for h in (2, 3):
        tab = audit[audit.horizon.eq(h)].set_index("mechanism")
        np.testing.assert_allclose(
            tab.loc[["N", "O", "V"], "effective_mass"], [4 / 9, 2.5 / 9, 2.5 / 9]
        )
        np.testing.assert_allclose(
            tab.loc[["N", "O", "V", "pooled"], "accepted_rate"], [0.1, 0, 0.2, 0.1]
        )
        assert tab.loc["pooled", "n"] == 6
    # Move the large V observation out of the horizon-three admission only.
    left = base.copy()
    left.loc[left.mechanism.eq("V") & left.confirmed_h2.eq(10), "pair_ready_h3"] = False
    q, audit = calibrate_null(left)
    assert q[2] == 2 and audit.query("mechanism=='V' and horizon==3").n.item() == 1
    with pytest.raises(ValueError, match="calibration role"):
        calibrate_null(f.assign(role="test"))
    with pytest.raises(ValueError, match="support for V"):
        calibrate_null(base[~base.mechanism.eq("V")])
