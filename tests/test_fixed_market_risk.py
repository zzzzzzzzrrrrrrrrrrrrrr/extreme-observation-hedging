import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from hedging.evaluation.conditional_risk import ProjectionDistance
from hedging.simulation.market_conditional import (
    ConditionalFHS,
    FixedDesignBackground,
    JumpLaw,
    ScoreVol,
    market_state,
)


def test_fixed_market_causality_and_score_saturation():
    rng = np.random.default_rng(39)
    x = rng.normal(0, 0.012, 1000)
    altered = x.copy()
    altered[100:] *= -4
    spill, m, v = market_state(x, 0.01)
    ss, mm, vv = market_state(altered, 0.01)
    np.testing.assert_equal(v[:101], vv[:101])
    g = ScoreVol(0.0, 0.90, 0.08, 0.02, 4.0)
    assert g.score(3) == pytest.approx(34 / 11)
    assert g.score(1.0e7) == pytest.approx(4.0)
    z = rng.standard_t(5, size=(1000, 40))
    z[70:75, :] = np.nan
    bank = ConditionalFHS(z, m, spill)
    for (length, _), donors in bank.donors.items():
        assert not ((donors[:, 0] < 75) & (donors[:, 0] + length > 70)).any()
    b = FixedDesignBackground(x, spill, m, v, g, bank)
    c = FixedDesignBackground(altered, ss, mm, vv, g, bank)
    path = b(None, np.random.default_rng(40), 1000, 0.01)
    other = c(None, np.random.default_rng(40), 1000, 0.01)
    np.testing.assert_equal(path.market, x)
    np.testing.assert_equal(path.stock_innovations[:100], other.stock_innovations[:100])
    np.testing.assert_equal(path.market_variance[:101], other.market_variance[:101])


def test_hawkes_discrete_excitation_is_causal_and_subcritical():
    model = JumpLaw(
        -1.5,
        2.0,
        (0.05, 0.1, 0.6),
        (0.05, 0.45, 0.5, 0.6, 0.2, 0.1),
        (0.0, 0.12, 0.1),
        (0.20, 1.0, 0.0, 0.0),
        (0.12, 0.8, 0.0, 0.0),
        (5.0, 0.7),
    )
    signals = np.zeros(200)
    altered = signals.copy()
    altered[50:] = -3
    z, _ = model.draw(np.random.default_rng(102), signals, np.zeros(200))
    zz, _ = model.draw(np.random.default_rng(102), altered, np.zeros(200))
    np.testing.assert_equal(z[:50], zz[:50])
    assert np.any(z[50:] != zz[50:])
    assert model.branching_radius == 0.45


def test_exact_weighted_transport_and_tail_cdf():
    a, b = np.array([-10.0, 0.0, 3.0, 4.0]), np.array([-4.0, 0.0, 1.0, 8.0])
    ia, ib = np.array([0, 1, 1, 0]), np.array([0, 1, 0, 1])
    w = np.array([1, 2])
    dist = ProjectionDistance(a, b, ia, ib)
    assert dist(w) == pytest.approx(wasserstein_distance(a, b, w[ia], w[ib]))
    ones = np.ones(2)
    assert ProjectionDistance(a, b, ia, ib, 0.75, 1)(ones) == pytest.approx(4)
    assert ProjectionDistance(a, b, ia, ib, 0, 0.25)(ones) == pytest.approx(6)
