"""Regression checks for signed shifts, duplicate O marks and rare onset support."""

import numpy as np

from hedging.evaluation.shock_identification import (
    HawkesDensity,
    conditional_likelihood,
    features,
    known_onset_scores,
)
from hedging.simulation.daily_shocks import bipower, inject_mixture
from hedging.simulation.market_conditional import JumpLaw, ScoreVol


def test_bipower_uses_only_prior_adjacent_pairs():
    e = np.arange(1.0, 32.0)[:, None]
    observed = bipower(e, 5)
    t = 12
    expected = np.sqrt(np.pi / 2 * np.mean(e[t - 6 : t - 1] * e[t - 5 : t]))
    np.testing.assert_allclose(observed[t], expected)
    e[t:] *= -100
    np.testing.assert_array_equal(bipower(e, 5)[: t + 1], observed[: t + 1])
    e[t - 3] = np.nan
    assert np.isnan(bipower(e, 5)[t])


def test_unsigned_features_respond_to_both_slope_directions():
    rng = np.random.default_rng(23)
    x = rng.normal(0, 0.01, 80)
    y = 0.8 * x + rng.normal(0, 0.01, 80)
    pre = 50
    b = np.linalg.lstsq(np.c_[np.ones(pre), x[:pre]], y[:pre], rcond=None)[0]
    baseline = np.c_[np.ones(80), x] @ b
    plus = y.copy()
    minus = y.copy()
    plus[pre:] = baseline[pre:] + 2 * x[pre:]
    minus[pre:] = baseline[pre:] - 2 * x[pre:]
    p = features(plus, x, pre, 5)
    n = features(minus, x, pre, 5)
    np.testing.assert_allclose(np.array(p)[[5, 7, 9]], np.array(n)[[5, 7, 9]])
    assert p[6] > 0 > n[6]
    plus[pre + 6 :] = 1e7
    np.testing.assert_array_equal(p, features(plus, x, pre, 5))


def test_reversal_cannot_stack_on_spontaneous_background_jump():
    class Forced:
        params = {
            "V": {"rate": 0.0},
            "persistent": {"rate": 0.0},
            "short": {"rate": 0.0},
        }

        def draw(self, kind, n, rng):
            assert kind == "O"
            return np.array([3.0]), np.array([0.5]), np.array([1])

    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, 48)
    eps = rng.normal(0, 0.01, 48)
    jumps = np.arange(48) % 2 == 1
    y, info = inject_mixture(x, eps, 1.0, jumps, Forced(), 1.0, rng)
    np.testing.assert_allclose(y - (x + eps), info["additive"], atol=1e-15)
    assert not info["additive"][jumps].any()
    assert info["blocked_reverse"] > 0


def test_onset_integrates_rare_mark_which_prior_nodes_can_miss():
    gas = ScoreVol(0.0, 0.9, 0.01, 0.0, 5.0)
    law = JumpLaw(
        -2.0,
        1.5,
        (0.02, 0.1, 0.7),
        (0.02, 0.1, 0.1, 0.7, 0.05, 0.03),
        (0.0, 0.0, 0.0),
        (0.2, 0.5, 0.0, 0.0),
        (0.2, 0.5, 0.0, 0.0),
        (5.0, 0.7),
    )
    z = np.zeros(9)
    den = HawkesDensity(gas, law, z, z)
    pre = 3
    x = np.ones(9)
    y = np.zeros(9)
    y[pre] = 12
    b = np.array([0.0])
    scale = np.ones(1)
    state = den.prefilter(x, y[:pre], b, scale)
    grid = {"scale": 1.0, "ranks": np.random.default_rng(7).random((128, 2))}
    atoms = (
        np.array([0.0, 12.0]),
        np.array([2.0, 2.0]),
        np.array([0.999, 0.001]),
        None,
    )
    result = conditional_likelihood(den, x, y, pre, b, scale, state, "B", atoms, grid)
    at_true = den.step(
        pre, 12.0, 1.0, 12.0, 1.0, state[1], state[2], require_jump=False
    )[0][0]
    np.testing.assert_allclose(result[7][0], at_true + np.log(0.001))
    missed = known_onset_scores(
        den,
        x,
        y,
        pre,
        b,
        scale,
        state,
        "B",
        (np.zeros(64), np.ones(64), np.zeros(64)),
        1.0,
    )
    assert np.isneginf(missed[0])
