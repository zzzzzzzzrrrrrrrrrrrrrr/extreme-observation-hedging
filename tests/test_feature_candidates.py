"""Synthetic formula, information-time and complete-clock oracles for candidates."""

from dataclasses import replace

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.features import FEATURE_COLUMNS
from hedging.features.methods.causal import (
    FeatureSettings,
    build_features,
    build_features_dense,
)
from hedging.features.methods.glr import (
    GLR_COLUMNS,
    GLRSettings,
    build_glr_features,
    profile_gains,
)
from hedging.features.methods.market_residual_features import (
    AlignmentSettings,
    alignment_feature_columns,
    alignment_features_dense,
    build_alignment_features,
)
from hedging.reference import ReferenceResult, ReferenceSpecification
from hedging.reference.methods.ew import (
    ReferenceSettings,
    estimate_reference,
    estimate_reference_dense,
)

INCLUDE = PairSelection(
    stock_terminal=True, stock_unknown=True, market_terminal=True, market_unknown=True
)
FEATURE_SETTINGS = FeatureSettings(
    lookback_sessions=4,
    min_periods=2,
    fast_half_life=2,
    slow_half_life=5,
    event_threshold=3,
    beta_shrinkage=0.1,
)


def history(x, y):
    sessions = np.arange(len(x))
    stock = pd.DataFrame(
        {
            "series_id": "asset",
            "session": sessions,
            "excess_return": y,
            "available_at": sessions,
            "is_terminal": False,
            "status": "observed",
        }
    )
    market = stock.drop(columns=["series_id", "is_terminal"]).assign(excess_return=x)
    return prepare_observations(
        TradingCalendar(sessions, previous_session=-1), ["asset"], stock, market
    )


def reference(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    source = history(x, y)
    rows = pd.DataFrame(
        {
            "series_id": "asset",
            "session": np.arange(len(x)),
            "market_excess": x,
            "stock_excess": y,
            "alpha_before": 0.0,
            "beta_before": 0.0,
            "scale_before": 1.0,
            "residual_selected": True,
        }
    )
    return ReferenceResult(
        rows,
        source,
        0,
        len(x) - 1,
        ReferenceSpecification("hand/v1", {}),
        INCLUDE,
        INCLUDE,
    )


def baseline(q, z):
    values = np.zeros((len(q), len(FEATURE_COLUMNS)))
    for name, inputs in (
        ("market_excess", q),
        ("standardized_residual", z),
        ("market_volatility", 1.0),
    ):
        values[:, FEATURE_COLUMNS.index(name)] = inputs
    return values


def table(values):
    frame = pd.DataFrame(values, columns=FEATURE_COLUMNS)
    frame.insert(0, "session", np.arange(len(values)))
    frame.insert(0, "series_id", "asset")
    return frame


def test_alignment_formulas_distinguish_componentwise_and_product_clipping():
    settings = AlignmentSettings(windows=(2,), clip=2)
    got = alignment_features_dense(baseline([4, 1], [1, 4]), settings)
    expected = [1, 8 / np.sqrt(17), 4 / np.sqrt(5), 8.5, 16 / 17, 8.5]
    np.testing.assert_allclose(got[-1], expected)
    assert got[-1, 2] != pytest.approx(4 / np.sqrt(17))  # Clipped-product score.
    assert np.isnan(got[0, 1:]).all()
    zeros = alignment_features_dense(baseline([0, 0], [0, 0]), settings)
    assert np.isnan(zeros[-1, 1:3]).all()
    np.testing.assert_array_equal(zeros[-1, 3:], 0)


def test_alignment_subsets_windows_and_table_match_dense_without_truth():
    settings = AlignmentSettings(windows=(2, 3), clip=2)
    values = baseline([1, -1, 2, 4, 3], [2, 1, -1, 3, 2])
    names = ("residual_energy_3", "market_residual_alignment_2")
    dense = alignment_features_dense(values, settings)
    selected = alignment_features_dense(values, settings, feature_columns=names)
    indices = [alignment_feature_columns(settings).index(name) for name in names]
    np.testing.assert_allclose(selected, dense[:, indices], equal_nan=True)
    frame = table(values)
    got = build_alignment_features(
        frame.sample(frac=1, random_state=3),
        TradingCalendar(range(5)),
        settings,
        feature_columns=names,
    )
    assert list(got) == ["series_id", "session", *names]
    np.testing.assert_allclose(got[list(names)], selected, equal_nan=True)
    with pytest.raises(ValueError):
        build_alignment_features(
            frame.assign(true_beta=1), TradingCalendar(range(5)), settings
        )


def test_alignment_missing_values_gaps_causality_and_independent_paths():
    settings = AlignmentSettings(windows=(2,), clip=2)
    base = baseline([1, 2, 3, 4, 5], [1, 1, np.nan, 1, 1])
    got = alignment_features_dense(base, settings)
    assert np.isnan(got[2:4, 1:5]).all()
    assert np.isfinite(got[:, -1][1:]).all()  # Market energy needs no z.
    assert np.isfinite(got[4]).all()
    changed = base.copy()
    changed[3:] *= 7
    batched = alignment_features_dense(np.stack([base, changed]), settings)
    np.testing.assert_allclose(batched[0], got, equal_nan=True)
    np.testing.assert_allclose(batched[1, :3], got[:3], equal_nan=True)
    with pytest.raises(ValueError, match="Every market session"):
        build_alignment_features(
            table(base).drop(index=2), TradingCalendar(range(5)), settings
        )


def direct_gains(r, a, minimum):
    """Enumerate scalar suffix/block likelihoods independently of vector arithmetic."""
    n = len(r)
    b, v = [], []
    for length in range(minimum, n + 1):
        rr, aa = r[-length:], a[-length:]
        energy = sum(float(x) ** 2 for x in aa)
        cross = sum(float(x) * float(y) for x, y in zip(aa, rr, strict=True))
        b.append(cross**2 / (2 * energy) if energy else 0)
        sse = sum(float(y) ** 2 for y in rr)
        v.append(
            (sse - length - length * np.log(sse / length)) / 2 if sse > length else 0
        )
    penalty = np.log(n) / 2 + np.log(n - minimum + 1)
    blocks = [y * y / 2 - np.log(n) / 2 for y in r]
    blocks += [(r[i] ** 2 + r[i + 1] ** 2) / 2 - np.log(n) for i in range(n - 1)]
    return np.array(
        [
            max(0, max(b) - penalty),
            max(0, max(blocks) - np.log(2 * n - 1)),
            max(0, max(v) - penalty),
        ]
    )


@pytest.mark.parametrize("minimum", [1, 2, 4])
def test_glr_matches_independent_suffix_and_adjacent_block_likelihoods(minimum):
    r, a = np.array([1, -4, 3, 2.0]), np.array([2, -1, 1, 0.0])
    np.testing.assert_allclose(
        profile_gains(r, a, minimum), direct_gains(r, a, minimum)
    )
    assert profile_gains(r, np.zeros(4), minimum)[0] == 0


def test_glr_one_session_has_exact_beta_outlier_equality():
    got = profile_gains(
        np.array([[0.1], [4.0], [-5.0]]), np.array([[3.0], [2.0], [-1.0]]), 1
    )
    np.testing.assert_array_equal(got[:, 0], got[:, 1])
    assert profile_gains([4], [0], 1)[0] == 0


@pytest.mark.parametrize("rule", ["frozen", "updated"])
def test_glr_reference_rules_use_prior_coefficients_and_frozen_scale(rule):
    ref = reference([1, 2, -1, 3, 1], [2, 5, -2, 4, 3])
    ref.rows["alpha_before"] = [0.5, 0.2, 0.4, 1.0, -1.0]
    ref.rows["beta_before"] = [0.1, 0.5, 0.7, 0.2, 2.0]
    ref.rows["scale_before"] = [2, 3, 4, 5, 6]
    settings = GLRSettings(window=3, minimum_post=2, reference_rule=rule)
    got = build_glr_features(ref, settings)
    for end in range(2, 5):
        start = end - 2
        window = ref.rows.iloc[start : end + 1]
        coefficients = ref.rows.iloc[start] if rule == "frozen" else window
        scale = ref.rows.scale_before.iloc[start]
        r = (
            window.stock_excess.to_numpy()
            - coefficients.alpha_before
            - coefficients.beta_before * window.market_excess.to_numpy()
        ) / scale
        a = window.market_excess.to_numpy() / scale
        expected = direct_gains(np.asarray(r), a, 2)
        np.testing.assert_allclose(
            got.loc[end, list(GLR_COLUMNS)].to_numpy(float),
            [expected[0], expected[0] - max(expected[1:])],
        )
    changed = ref.rows.copy()
    changed.loc[4, ["stock_excess", "alpha_before", "scale_before"]] *= 9
    changed["true_beta"] = (
        999  # Extra truth metadata cannot enter selected observable inputs.
    )
    after = build_glr_features(replace(ref, rows=changed), settings)
    assert_frame_equal(got.iloc[:4], after.iloc[:4])
    assert_frame_equal(
        got,
        build_glr_features(
            replace(ref, rows=ref.rows.sample(frac=1, random_state=1)), settings
        ),
    )


def test_glr_missing_selection_clock_and_oracle_boundaries():
    ref = reference([1, 2, 1, 2, 1], [1, 4, 2, 3, 2])
    settings = GLRSettings(window=2, minimum_post=1)
    ref.rows.loc[2, "residual_selected"] = False
    got = build_glr_features(ref, settings)
    assert got.loc[2:3, list(GLR_COLUMNS)].isna().all().all()
    assert got.loc[4, list(GLR_COLUMNS)].notna().all()
    ref.rows.loc[4, "stock_excess"] = np.nan
    assert build_glr_features(ref, settings).loc[4, list(GLR_COLUMNS)].isna().all()
    with pytest.raises(ValueError, match="expected session"):
        build_glr_features(replace(ref, rows=ref.rows.drop(index=2)), settings)
    with pytest.raises(ValueError, match="observable"):
        GLRSettings(window=2, minimum_post=1, reference_rule="oracle")
    with pytest.raises(TypeError):
        build_glr_features(ref, settings, oracle_beta=1)


def test_dense_reference_and_features_match_keyed_producers_and_weight_formula():
    x = np.array([0.01, -0.02, 0.03, -0.01, 0.04, 0.02, -0.03, 0.01])
    y = 1.3 * x + np.array([0.001, -0.003, 0.001, 0.002, -0.001, 0.004, -0.002, 0.003])
    market = np.stack([x, 2 * x])
    stock = np.stack([np.stack([y, -y]), np.stack([3 * y, y])])
    settings = ReferenceSettings(half_life=3, min_observations=3, shrinkage=0.1)
    dense = estimate_reference_dense(market, stock, settings)
    features = build_features_dense(dense, FEATURE_SETTINGS)
    for family in range(2):
        for path in range(2):
            keyed = estimate_reference(
                history(market[family], stock[family, path]),
                settings,
                residual_selection=INCLUDE,
                update_selection=INCLUDE,
                start=0,
                end=7,
            )
            for name, values in dense.items():
                np.testing.assert_allclose(
                    values[family, path],
                    keyed.rows[name].to_numpy(float),
                    equal_nan=True,
                )
            expected = build_features(keyed, FEATURE_SETTINGS)
            np.testing.assert_allclose(
                features[family, path],
                expected[list(FEATURE_COLUMNS)].to_numpy(float, na_value=np.nan),
                equal_nan=True,
            )
    weights = 2.0 ** (-np.arange(2, -1, -1) / 3)
    weights /= weights.sum()
    mean_x, mean_y = weights @ x[:3], weights @ y[:3]
    variance_x = weights @ ((x[:3] - mean_x) ** 2)
    beta = 0.9 * (weights @ ((x[:3] - mean_x) * (y[:3] - mean_y))) / variance_x + 0.1
    alpha = mean_y - beta * mean_x
    errors = y[:3] - alpha - beta * x[:3]
    scale = np.sqrt(weights @ (errors * errors))
    se = 0.9 * scale * np.sqrt(sum(weights**2 * (x[:3] - mean_x) ** 2)) / variance_x
    np.testing.assert_allclose(
        [
            dense[name][0, 0, 3]
            for name in (
                "alpha_before",
                "beta_before",
                "scale_before",
                "beta_se_before",
            )
        ],
        [alpha, beta, scale, se],
    )
    assert np.isnan(dense["beta_before"][..., :3]).all()
    np.testing.assert_array_equal(dense["update_count"][0, 0], np.arange(1, 9))
    changed = stock.copy()
    changed[..., 6:] *= 2
    altered = build_features_dense(
        estimate_reference_dense(market, changed, settings), FEATURE_SETTINGS
    )
    np.testing.assert_allclose(
        altered[..., :6, :], features[..., :6, :], equal_nan=True
    )
    stock[0, 0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        estimate_reference_dense(market, stock, settings)
    dense["update_applied"][0, 0, 3] = False
    with pytest.raises(ValueError, match="all updates admitted"):
        build_features_dense(dense, FEATURE_SETTINGS)


def test_overflow_and_invalid_configuration_fail_explicitly():
    with pytest.raises(FloatingPointError):
        alignment_features_dense(
            baseline([1e308, 1], [1, 1]), AlignmentSettings(windows=(2,), clip=2)
        )
    with pytest.raises(FloatingPointError):
        profile_gains([1e308, 1], [1, 1], 1)
    with pytest.raises(FloatingPointError):
        profile_gains([1, 0], [1e154, 0], 1)
    for windows, clip in (((True,), 2), ((2, 2), 2), ((2,), np.inf)):
        with pytest.raises(ValueError):
            AlignmentSettings(windows=windows, clip=clip)
    with pytest.raises(ValueError):
        GLRSettings(window=2, minimum_post=True)
