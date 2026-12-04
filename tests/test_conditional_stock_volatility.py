import numpy as np
import pytest

from hedging.simulation.filtered_volatility import StockFilter


def test_history_matches_simulated_predictable_stock_scales():
    filt = StockFilter(0.15, 0.70, 0.05)
    z = np.array([-2.1, 1.6, -0.3, 0.5])
    market = np.array([0.5, -3.0, 0.4, 1.0])
    u = filt.generate(z, market)
    h = filt.history(u[:, None], market)[:, 0]
    np.testing.assert_allclose(u, np.sqrt(h) * z)
    assert h[0] == 1.0
    assert h[1] == pytest.approx(0.1 + 0.15 * 2.1**2 + 0.7 + 0.05 * 0.5**2)
    changed = market.copy()
    changed[1] *= 3
    np.testing.assert_array_equal(filt.generate(z, changed)[:2], u[:2])


def test_missing_stock_shock_advances_forecast_with_expected_energy():
    filt = StockFilter(0.2, 0.6, 0.1)
    h = filt.history(
        np.array([[np.nan, 2.0], [np.nan, np.nan], [1.0, 1.0]]), [2.0, 1.0, 0.0]
    )
    np.testing.assert_allclose(h[1], [1.3, 1.9])
    np.testing.assert_allclose(h[2], 0.2 + 0.8 * h[1])
    with pytest.raises(ValueError):
        StockFilter(0.3, 0.6, 0.2)
