"""Complete-clock and causal contracts for dense EW with unavailable stocks."""

import numpy as np
import pandas as pd
import pytest

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.reference.methods.ew import (
    ReferenceSettings,
    estimate_reference,
    estimate_reference_dense,
)


SELECT = PairSelection(
    stock_terminal=False,
    stock_unknown=False,
    market_terminal=False,
    market_unknown=False,
)
SETTINGS = ReferenceSettings(half_life=2, min_observations=3, shrinkage=0.1)


def keyed_reference(market, stocks, settings, *, as_result=False):
    """Deliver missing stock returns as absent facts on an explicit clock."""
    sessions = np.arange(len(market))
    market_facts = pd.DataFrame(
        dict(
            session=sessions,
            excess_return=market,
            status="observed",
            available_at=sessions,
        )
    )
    stock_facts = pd.concat(
        [
            market_facts.assign(
                series_id=f"stock-{index}", excess_return=values, is_terminal=False
            ).dropna(subset=["excess_return"])
            for index, values in enumerate(stocks)
        ],
        ignore_index=True,
    )
    history = prepare_observations(
        TradingCalendar(sessions, previous_session=-1),
        [f"stock-{index}" for index in range(len(stocks))],
        stock_facts,
        market_facts,
    )
    result = estimate_reference(
        history,
        settings,
        residual_selection=SELECT,
        update_selection=SELECT,
        start=sessions[0],
        end=sessions[-1],
    )
    return result if as_result else result.rows


def test_dense_missing_matches_keyed_for_distinct_masks_and_empty_paths():
    time = np.arange(12)
    market = 0.02 * np.sin(time[None, :] + np.array([[0.3], [1.0]]))
    stock = np.array([0.7, 1.3, 1.9])[None, :, None] * market[
        :, None, :
    ] + 0.003 * np.cos(time[None, None, :] + np.arange(3)[None, :, None])
    stock[0, 0, [1, 5, 6, 7]] = np.nan
    stock[0, 1, :3] = np.nan
    stock[0, 2] = np.nan
    stock[1, 0, [3, 6]] = np.nan
    stock[1, 1, [0, 2, 4, 8]] = np.nan
    stock[1, 2, 8:] = np.nan
    result = estimate_reference_dense(market, stock, SETTINGS, allow_missing=True)

    for family in range(2):
        keyed = keyed_reference(market[family], stock[family], SETTINGS)
        for path in range(3):
            expected = keyed.loc[keyed.series_id.eq(f"stock-{path}")]
            assert expected.session.tolist() == time.tolist()
            for name, values in result.items():
                assert values.shape == stock.shape
                np.testing.assert_allclose(
                    values[family, path],
                    expected[name].to_numpy(),
                    rtol=1e-12,
                    atol=1e-14,
                    equal_nan=True,
                    err_msg=f"family={family}, stock={path}, field={name}",
                )
    np.testing.assert_array_equal(result["update_count"][0, 2], 0)
    assert np.isnan(result["beta_after"][0, 2]).all()
    assert np.isnan(result["residual"][~np.isfinite(stock)]).all()


def test_missing_dates_decay_weights_without_compressing_the_clock():
    settings = ReferenceSettings(half_life=1, min_observations=2, shrinkage=0.25)
    market = np.array([[0.01, -0.02, 0.03, 0.04, -0.01, 0.02, -0.03]])
    stock = np.array([[[0.025, -0.03, 0.055, np.nan, np.nan, np.nan, 0.06]]])
    result = estimate_reference_dense(market, stock, settings, allow_missing=True)
    for name in ("alpha_after", "beta_after", "scale_after"):
        np.testing.assert_allclose(result[name][0, 0, 3:6], result[name][0, 0, 2])
    np.testing.assert_array_equal(result["update_count"][0, 0], [1, 2, 3, 3, 3, 3, 4])

    # At close 6, valid observations retain their actual ages 6, 5, 4, 0.
    keep = np.array([0, 1, 2, 6])
    x, y = market[0, keep], stock[0, 0, keep]
    weights = 0.5 ** (6 - keep)
    weights /= weights.sum()
    design = np.column_stack([np.ones(len(x)), x])
    ols = np.linalg.solve(
        design.T @ (weights[:, None] * design), design.T @ (weights * y)
    )
    beta = (1 - settings.shrinkage) * ols[1] + settings.shrinkage
    alpha = weights @ (y - beta * x)
    scale = np.sqrt(weights @ (y - alpha - beta * x) ** 2)
    for name, expected in (
        ("alpha_after", alpha),
        ("beta_after", beta),
        ("scale_after", scale),
    ):
        assert result[name][0, 0, -1] == pytest.approx(expected)
    assert result["residual"][0, 0, -1] == pytest.approx(
        stock[0, 0, -1]
        - result["alpha_after"][0, 0, 2]
        - result["beta_after"][0, 0, 2] * market[0, -1]
    )


def test_future_returns_and_future_availability_do_not_change_past():
    market = np.array([[0.01, -0.03, 0.02, 0.04, -0.01, 0.02, -0.02, 0.03]])
    stock = np.array([[[0.025, np.nan, 0.035, 0.07, -0.015, np.nan, 0.01, 0.05]]])
    before = estimate_reference_dense(market, stock, SETTINGS, allow_missing=True)
    changed_market, changed_stock = market.copy(), stock.copy()
    changed_market[:, 5:] *= -3
    changed_stock[:, :, 5:] = [0.2, np.nan, -0.3]
    after = estimate_reference_dense(
        changed_market, changed_stock, SETTINGS, allow_missing=True
    )
    for name in before:
        np.testing.assert_array_equal(before[name][..., :5], after[name][..., :5])


def test_missing_is_opt_in_and_infinite_or_missing_market_returns_are_rejected():
    market = np.array([[0.01, -0.02, 0.03, 0.04]])
    stock = np.array([[[0.02, -0.03, 0.05, 0.07]]])
    default = estimate_reference_dense(market, stock, SETTINGS)
    permitted = estimate_reference_dense(market, stock, SETTINGS, allow_missing=True)
    for name in default:
        np.testing.assert_array_equal(default[name], permitted[name])
    missing = stock.copy()
    missing[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="allow_missing"):
        estimate_reference_dense(market, missing, SETTINGS)
    for invalid in (np.inf, -np.inf):
        missing[0, 0, 1] = invalid
        with pytest.raises(ValueError, match="finite"):
            estimate_reference_dense(market, missing, SETTINGS, allow_missing=True)
    for invalid in (np.nan, np.inf, -np.inf):
        bad_market = market.copy()
        bad_market[0, 1] = invalid
        with pytest.raises(ValueError, match="finite"):
            estimate_reference_dense(bad_market, stock, SETTINGS, allow_missing=True)


def test_dense_causal_features_with_missing_stocks_match_keyed_public_call():
    from hedging.features.methods.causal import (
        FeatureSettings,
        build_features,
        build_features_dense,
    )

    market = np.sin(np.arange(40)) * 0.02
    stocks = np.array([0.7, 1.3])[:, None] * market + 0.003 * np.cos(
        np.arange(40) * 0.7
    )
    stocks[0, [2, 8, 12]] = np.nan
    stocks[1, [1, 11, 12, 13]] = np.nan
    reference = keyed_reference(market, stocks, SETTINGS, as_result=True)
    settings = FeatureSettings(
        lookback_sessions=5,
        min_periods=3,
        fast_half_life=2,
        slow_half_life=5,
        event_threshold=3,
        beta_shrinkage=0.1,
    )
    expected = build_features(reference, settings)
    dense = estimate_reference_dense(
        market[None], stocks[None], SETTINGS, allow_missing=True
    )
    actual = build_features_dense(dense, settings, allow_missing=True)
    for path in range(2):
        rows = expected.loc[expected.series_id.eq(f"stock-{path}")].iloc[:, 2:]
        np.testing.assert_allclose(
            actual[0, path],
            rows.to_numpy(dtype=float, na_value=np.nan),
            atol=1e-12,
            rtol=1e-12,
            equal_nan=True,
        )
    with pytest.raises(ValueError, match="complete"):
        build_features_dense(dense, settings)
