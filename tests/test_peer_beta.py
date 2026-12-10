"""Independent algebra, information timing and calendar-support checks."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import hadamard

from hedging.features.methods.peer_beta import (
    PeerBetaSettings,
    build_peer_beta_features,
)


SETTINGS = PeerBetaSettings(
    fast_window=3,
    slow_window=8,
    min_slow=6,
    covariance_shrinkage=0.0,
    variance_floor=1e-12,
)


def exact_panel(changes, change_covariance):
    """Orthogonal residual rows give the specified pre-floor slope covariance."""
    changes = np.asarray(changes)
    count = len(changes)
    signs = hadamard(8)
    slow_x, fast_x = signs[1].astype(float), np.array([-1.0, 0.0, 1.0])
    # Sxx values are 8 and 2. OLS slow residual covariance divides by 8-2.
    residual = (
        np.linalg.cholesky(np.asarray(change_covariance) / (1 / 8 + 1 / 2))
        @ signs[2 : 2 + count]
        * np.sqrt(6 / 8)
    )
    beta = np.arange(count) * 0.3 + 0.6
    intercept = np.arange(count) - 2.0
    slow_y = intercept[:, None] + beta[:, None] * slow_x + residual
    fast_y = intercept[:, None] + (beta + changes)[:, None] * fast_x
    return np.r_[slow_x, fast_x][None], np.c_[slow_y, fast_y][None]


def test_zero_between_variance_pools_changes_not_beta_levels():
    x, y = exact_panel(np.full(5, 0.25), np.eye(5))
    original = y.copy()
    result = build_peer_beta_features(x, y, SETTINGS)
    assert result["between_variance"][0, -1] == 0.0
    for name in ("own_beta_change", "pooled_beta_change", "group_beta_change"):
        assert result[name][0, -1] == pytest.approx(0.25)
    assert result["own_minus_peer_change"][0, -1] == pytest.approx(0, abs=1e-12)
    assert result["own_beta_change_se"][0, -1] ** 2 == pytest.approx(1.0)
    assert result["pooled_beta_change_se"][0, -1] ** 2 == pytest.approx(0.2)
    assert all(np.isnan(values[:, :-1]).all() for values in result.values())
    np.testing.assert_array_equal(y, original)


def test_heterogeneous_changes_have_partial_pooling_and_mean_uncertainty():
    # Cross-sectional sample variance 2.5 less unit observation noise gives
    # tau²=1.5, shrinkage .6 and posterior covariance .6I+.08*11'.
    x, y = exact_panel([-2, -1, 0, 1, 2], np.eye(5))
    result = build_peer_beta_features(x, y, SETTINGS)
    assert result["between_variance"][0, -1] == pytest.approx(1.5)
    assert result["group_beta_change"][0, -1] == pytest.approx(0, abs=1e-12)
    assert result["pooled_beta_change"][0, -1] == pytest.approx(-1.2)
    assert result["pooled_beta_change_se"][0, -1] ** 2 == pytest.approx(0.68)
    assert result["own_minus_peer_change"][0, -1] == pytest.approx(-2.5)


def test_correlated_noise_is_not_counted_as_independent_stock_information():
    covariance = 0.2 * np.eye(5) + 0.8 * np.ones((5, 5))
    x, y = exact_panel(np.full(5, 0.25), covariance)
    unshrunk = build_peer_beta_features(x, y, SETTINGS)
    # Equicorrelation .8 leaves variance .8+.2/5=.84, not 1/5.
    assert unshrunk["pooled_beta_change_se"][0, -1] ** 2 == pytest.approx(0.84)
    half = build_peer_beta_features(x, y, replace(SETTINGS, covariance_shrinkage=0.5))
    # Half-diagonal shrinkage reduces off-diagonal covariance to .4.
    assert half["pooled_beta_change_se"][0, -1] ** 2 == pytest.approx(0.52)


def test_unequal_correlated_noise_uses_gls_not_equal_average():
    # C^-1*1 is [0,1], so the complete-pool estimate is the peer's .3,
    # not the arithmetic mean .2, with variance 1.
    x, y = exact_panel([0.1, 0.3], [[4, 1], [1, 1]])
    result = build_peer_beta_features(x, y, SETTINGS)
    assert result["between_variance"][0, -1] == 0.0
    assert result["group_beta_change"][0, -1] == pytest.approx(0.3)
    assert result["pooled_beta_change"][0, -1] == pytest.approx(0.3)
    assert result["pooled_beta_change_se"][0, -1] ** 2 == pytest.approx(1.0)


def test_common_fast_slope_shift_preserves_precision_and_disagreement():
    x, y = exact_panel([-2, -1, 0, 1, 2], np.eye(5))
    changed = y.copy()
    changed[..., -3:] += 0.7 * x[:, None, -3:]
    before = build_peer_beta_features(x, y, SETTINGS)
    after = build_peer_beta_features(x, changed, SETTINGS)
    translated = {"own_beta_change", "pooled_beta_change", "group_beta_change"}
    for name in before:
        assert after[name][0, -1] == pytest.approx(
            before[name][0, -1] + (0.7 if name in translated else 0.0)
        )


def test_future_changes_and_input_truncation_cannot_change_past_statistics():
    rng = np.random.default_rng(712)
    x = rng.normal(size=(3, 45))
    y = rng.normal(size=(3, 5, 45)) + x[:, None]
    y[0, 2, 12] = np.nan
    original = build_peer_beta_features(x, y, SETTINGS)
    altered_x, altered_y = x.copy(), y.copy()
    altered_x[:, 28:] += 7
    altered_y[..., 28:] *= -3
    altered_y[2, :, 30:] = np.nan
    changed = build_peer_beta_features(altered_x, altered_y, SETTINGS)
    truncated = build_peer_beta_features(x[:, :28], y[..., :28], SETTINGS)
    for name, values in original.items():
        np.testing.assert_array_equal(changed[name][:, :28], values[:, :28])
        np.testing.assert_array_equal(truncated[name], values[:, :28])
        # Independent families must not borrow from one another.
        for i in range(3):
            separate = build_peer_beta_features(x[i : i + 1], y[i : i + 1], SETTINGS)
            np.testing.assert_allclose(
                separate[name], values[i : i + 1], equal_nan=True
            )


def test_missing_dates_preserve_windows_and_common_support():
    rng = np.random.default_rng(777)
    x = rng.normal(size=(1, 12))
    y = rng.normal(size=(1, 3, 12))
    # At t=11 the slow window is calendar positions 1..8 and fast is 9..11.
    y[0, 1, [1, 2]] = np.nan
    supported = build_peer_beta_features(x, y, SETTINGS)
    assert np.isfinite(supported["pooled_beta_change"][0, -1])
    early_changed = y.copy()
    early_changed[:, :, 0] = 1e8
    same = build_peer_beta_features(x, early_changed, SETTINGS)
    for name in supported:
        assert supported[name][0, -1] == same[name][0, -1]
    insufficient = y.copy()
    insufficient[0, 2, 3] = np.nan
    # Five common slow rows remain, even though each member has >=6 rows.
    missing = build_peer_beta_features(x, insufficient, SETTINGS)
    assert all(np.isnan(values[0, -1]) for values in missing.values())
    fast_missing = y.copy()
    fast_missing[0, 2, 10] = np.nan
    missing = build_peer_beta_features(x, fast_missing, SETTINGS)
    assert all(np.isnan(values[0, -1]) for values in missing.values())


def test_constant_market_and_absent_members_are_unavailable():
    x, y = exact_panel([0.1, 0.3], np.eye(2))
    for region in (slice(None, 8), slice(8, None), slice(None)):
        constant = x.copy()
        constant[:, region] = 0.1
        result = build_peer_beta_features(constant, y, SETTINGS)
        assert all(np.isnan(values).all() for values in result.values())
    absent = y.copy()
    absent[:, 1] = np.nan
    result = build_peer_beta_features(x, absent, SETTINGS)
    assert all(np.isnan(values).all() for values in result.values())


def test_reject_invalid_settings_and_arrays():
    for change in (
        {"fast_window": 1},
        {"slow_window": True},
        {"min_slow": 2},
        {"min_slow": 9},
        {"covariance_shrinkage": np.nan},
        {"covariance_shrinkage": 1.1},
        {"covariance_shrinkage": -0.1},
        {"variance_floor": 0},
        {"variance_floor": True},
    ):
        with pytest.raises(ValueError):
            replace(SETTINGS, **change)
    x, y = exact_panel([0.1, 0.3], np.eye(2))
    for market, stock in (
        (x[0], y),
        (x, y[0]),
        (x, y[:, :1]),
        (x[:, :-1], y),
        (np.full_like(x, np.inf), y),
        (x * np.nan, y),
        (x, np.full_like(y, np.inf)),
        (x[:, :0], y[..., :0]),
    ):
        with pytest.raises(ValueError):
            build_peer_beta_features(market, stock, SETTINGS)
