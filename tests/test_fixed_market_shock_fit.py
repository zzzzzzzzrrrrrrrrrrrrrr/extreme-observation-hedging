"""Manufactured training-only oracles for incremental shock calibration."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hedging.simulation.methods.fixed_market.fit_shocks import (
    _fit_net_breaks,
    _null_path,
)


class Design:
    x = np.array([0.1, -0.1, 0.02, -0.05])

    def draw_with_flags(self, rng):
        eps = rng.normal(size=len(self.x))
        eps[0] = -4.0
        return SimpleNamespace(stock_innovations=eps), None


def test_o_v_and_b_nulls_use_per_stock_streams_and_different_floor_rules():
    market = Design()
    ids = np.array([72, 12])
    real_y = np.zeros((4, 2))
    real_y[2, 1] = np.nan
    scales = np.array([0.5, 0.6])
    beta = np.array([0.7, 0.3])

    def residual(x, y):
        return y - (x if y.ndim == 1 else x[:, None])

    for seed, rf in [(529330, None), (529381, 0.0001)]:
        args = (market, ids, beta, scales, real_y, residual, seed, 1)
        y, ee, guard = _null_path(*args, batch_reference=False, rf=rf)
        yy, ee2, n = _null_path(*args, batch_reference=True, rf=rf)
        np.testing.assert_equal(yy, y)
        np.testing.assert_equal(ee, ee2)
        assert guard == n
        assert np.isnan(y[2, 1]) and np.isnan(ee[2, 1])
        assert np.all(y[0] < -1) if rf is None else np.all(y[0] + rf >= -1)
        assert guard == 0 if rf is None else guard >= 2
        for j, stock in enumerate(ids):
            draw = np.random.default_rng([seed, stock, 1]).normal(size=4)
            expected = beta[j] * market.x[-1] + scales[j] * draw[-1]
            if rf is None or expected + rf >= -0.95:
                assert y[-1, j] == pytest.approx(expected)


def test_net_break_rates_use_exposures_and_full_stock_clusters():
    # Each issuer has 4 real versus 2 null persistent candidates per 10 eligible
    # sessions. Their retained score/energy gains are .5 and .25 respectively.
    rows = []
    for stock in (100, 300):
        for rep in (-1, 0, 1):
            for kind in ("short", "persistent"):
                count = 4 if kind == "persistent" and rep == -1 else 2
                score = 4 if count == 4 else 1
                rows.append(
                    dict(
                        stock=stock,
                        year=2006,
                        rep=rep,
                        kind=kind,
                        count=count,
                        exposure=10,
                        energy=2 * count,
                        score=score,
                        truth_score=0,
                    )
                )
    initial = {
        k: dict(half=h, bound=False) for k, h in [("short", 5.0), ("persistent", 40.0)]
    }
    result = _fit_net_breaks(pd.DataFrame(rows), initial, np.array([300, 100]))
    assert result["short"]["rate"] == 0
    assert not result["short"]["supported"]
    persistent = result["persistent"]
    assert persistent["supported"]
    assert persistent["rate"] == pytest.approx(0.2)
    assert persistent["gain"] == pytest.approx(0.75)
    assert persistent["pi"] == persistent["pi_q"] == 0.5
    assert persistent["signed_rate_lower"] == pytest.approx(0.2)
    assert persistent["weak_fraction"] == 0
