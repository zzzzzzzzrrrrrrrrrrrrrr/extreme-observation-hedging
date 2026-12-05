import numpy as np
import pytest
from scipy.special import stdtr, stdtrit

from hedging.simulation.methods.fixed_market.interventions import (
    add_variance_pulse,
    conditional_variance,
    mixed_path,
    stock_return,
)
from hedging.simulation.methods.fixed_market.background import JumpLaw, ScoreVol
from hedging.simulation.methods.fixed_market.paths import MechanismPath


def test_total_return_floor_is_invertible_and_preserves_normal_observations():
    rf = 0.0001
    raw = np.array([-20.0, -1.4, -1.0, -0.96, -0.95, -0.3, 0.4]) - rf
    obs = stock_return(raw, rf)
    assert (obs + rf > -1).all() and (np.diff(obs) > 0).all()
    np.testing.assert_array_equal(obs[-3:], raw[-3:])
    np.testing.assert_allclose(stock_return(obs, rf, inverse=True), raw, atol=1e-10)
    with pytest.raises(ValueError):
        stock_return(np.array([-1.01]), inverse=True)


def test_pulses_overlap_by_maximum_with_each_original_decay():
    variance = np.zeros(12)
    add_variance_pulse(variance, 2, 3.0, 2.0)
    first = variance.copy()
    add_variance_pulse(variance, 4, 0.8, 4.0)
    expected = first.copy()
    expected[4:] = np.maximum(first[4:], 0.8 * np.exp2(-np.arange(8) / 4))
    np.testing.assert_allclose(variance, expected)
    assert variance[4] == pytest.approx(1.5)


def test_full_conditional_variance_agrees_with_independent_quantile_integration():
    gas = ScoreVol(0.1, 0.8, 0.1, 0.1, 4.0)
    law = JumpLaw(
        -1.5,
        2.0,
        (0.01, 0.1, 0.7),
        (0.07, 0.1, 0.1, 0.7, 0.1, 0.1),
        (0.7, 0.0, 0.0),
        (0.12, 0.8, 0.0, 0.0),
        (0.15, 0.6, 0.0, 0.0),
        (4.0, 0.8),
    )
    q = (np.arange(200000) + 0.5) / 200000
    u = stdtr(4.0, 2.0 / 0.8)
    core = 0.8 * stdtrit(4.0, 1 - u + (2 * u - 1) * q)
    pos = 2 + 0.8 / 0.12 * ((1 - q) ** (-0.12) - 1)
    neg = -2 - 0.6 / 0.15 * ((1 - q) ** (-0.15) - 1)
    pp = 1 / (1 + np.exp(-0.7))
    p = -np.expm1(-0.07)
    weights = np.array([1 - p, p * pp, p * (1 - pp)])
    values = np.array([core, pos, neg])
    variance = weights @ (values**2).mean(axis=1) - (weights @ values.mean(axis=1)) ** 2
    e = np.array([[0.0], [2.0], [np.nan], [-3.0]])
    calculated = conditional_variance(e, [0.02], np.zeros(4), np.zeros(4), gas, law)
    assert calculated[0, 0] == pytest.approx(
        variance * (0.02 * np.exp(0.1)) ** 2, rel=6e-5
    )
    e[-1] = 100
    np.testing.assert_array_equal(
        calculated, conditional_variance(e, [0.02], np.zeros(4), np.zeros(4), gas, law)
    )


def test_realistic_path_uses_mechanism_interface_and_preserves_beta_under_v():
    class ConstantMarks:
        params = {"V": {"rate": 1.0}, "persistent": {"rate": 0}, "short": {"rate": 0}}

        def draw(self, kind, n, rng):
            assert kind == "V"
            return np.array([1.0]), np.array([2.0]), np.array([0])

    x = np.linspace(-0.02, 0.02, 44)
    eps = np.linspace(-0.05, 0.05, 44)
    eps[-1] = -1.4
    y, info = mixed_path(
        x,
        eps,
        0.4,
        np.zeros(44, bool),
        ConstantMarks(),
        0.0,
        np.random.default_rng(3),
        None,
        0.0,
    )
    path = info["path"]
    assert isinstance(path, MechanismPath)
    np.testing.assert_allclose(path.beta, 0.4)
    np.testing.assert_allclose(path.residual_multiplier[32:], np.sqrt(2.0))
    np.testing.assert_allclose(
        y, stock_return(path.beta * x + path.residual_multiplier * eps)
    )
    assert y[-1] > -1 and info["guard"] == 1
