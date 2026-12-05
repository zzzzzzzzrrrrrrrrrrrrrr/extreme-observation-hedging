import numpy as np
import pandas as pd
import pytest

from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.fixed_market import (
    FixedMarketFamily,
    FrozenStockLaw,
    JumpLaw,
    ScoreVol,
    OnsetCollision,
    paired_paths,
)


class TestMarks:
    def draw(self, k, count, rng):
        a, h = {"B": (-1.5, 4.0), "V": (3.0, 2.0), "O": (5.0, 0.5)}[k]
        return np.array([a]), np.array([h]), np.array([1])


def test_shared_onset_and_collision_guard():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.01, 50)
    eps = rng.normal(0, 0.015, len(x))
    flags = np.zeros(len(x), bool)
    t = 30
    paths = paired_paths(x, eps, 1.0, flags, t, TestMarks(), rng)
    assert paths["N"].shock_start.sum() == 0
    for kind, p in paths.items():
        np.testing.assert_array_equal(p.beta[:t], 1.0)
        np.testing.assert_array_equal(p.additive_shock[:t], 0.0)
        np.testing.assert_array_equal(p.residual_multiplier[:t], 1.0)
        if kind != "B":
            np.testing.assert_array_equal(p.beta, 1.0)
    assert paths["O"].additive_shock[t + 1] == -0.5 * paths["O"].additive_shock[t]
    assert paths["B"].beta[t + 4] == 0.25
    assert paths["V"].residual_multiplier[t] == 2
    flags[t + 1] = True
    p = paired_paths(x, eps, 1.0, flags, t, TestMarks(), rng, v_stress=1.5)
    assert p["O"].additive_shock[t + 1] == 0 and p["V"].residual_multiplier[t] == 1.5
    flags[t] = True
    with pytest.raises(OnsetCollision):
        paired_paths(x, eps, 1.0, flags, t, TestMarks(), rng)


def test_family_runs_through_current_monte_carlo_contract_and_subset_keeps_draws():
    law = FrozenStockLaw(
        "fixture",
        ScoreVol(0.0, 0.8, 0.1, 0.04, 5.0),
        JumpLaw(
            -2.0,
            2.0,
            (0.0, 0.0, 0.5),
            (0.0, 0.0, 0.0, 0.5, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.1, 0.5, 0.0, 0.0),
            (0.2, 0.4, 0.0, 0.0),
            (5.0, 0.8),
        ),
        0.01,
        TestMarks(),
        0.0,
        0.0,
    )
    market = pd.Series(
        np.sin(np.arange(50)) * 0.01, index=pd.bdate_range("2010-01-04", periods=50)
    )
    g = FixedMarketFamily(law, market, 0.8, 0.01, 30, pd.Timestamp("2009-12-31"))
    (full,) = run_monte_carlo(
        g, [FamilyRequest("family", 12, dict(N=14, B=27, V=92, O=37))]
    )
    (sub,) = run_monte_carlo(g, [FamilyRequest("family", 12, dict(B=27))])
    assert full.innovation_group_id == sub.innovation_group_id
    rows = full.history.at_session_closes()
    one = sub.history.at_session_closes()
    ident = sub.path_manifest.series_id.iat[0]
    np.testing.assert_array_equal(
        rows.loc[rows.series_id.eq(ident), "stock_excess"], one.stock_excess
    )
    np.testing.assert_array_equal(one.market_excess, market)
    assert not {"true_beta", "mechanism", "shock_start"}.intersection(rows)
    assert full.path_manifest.first_signal_session.eq(market.index[30]).all()
