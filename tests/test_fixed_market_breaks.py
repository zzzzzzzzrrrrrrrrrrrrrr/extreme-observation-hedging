import numpy as np
import pytest

from hedging.simulation.methods.fixed_market.break_calibration import (
    CoupledArrivalStream,
    break_sample,
    corrected_rates,
)
from hedging.simulation.methods.fixed_market.marks import separated_events


def test_exposure_weight_recovers_a_known_signal_when_count_mixture_does_not():
    # 2 true events carry six units of energy; 8 false events carry four.
    # Their slope gains are 2 and .25 respectively.
    real = [10, 100, 13, 10, 0]
    background = [8, 100, 1, 4, 0]
    result = corrected_rates(real, background)
    assert result["net_rate"] == pytest.approx(0.02)
    assert result["pi"] == pytest.approx(0.20)
    assert result["pi_q"] == pytest.approx(0.60)
    assert result["gain_corrected"] == pytest.approx(2)
    assert result["gain_count"] == pytest.approx(5.5)


def test_no_excess_or_absent_denominator_is_visible():
    result = corrected_rates([5, 100, 1, 4, 0], [8, 100, 2, 8, 0])
    assert result["rate_diff"] < 0 and result["net_rate"] == 0
    assert np.isnan(result["gain_count"])
    empty = corrected_rates([0, 50, 0, 0, 0], [0, 50, 0, 0, 0])
    assert np.isnan(empty["pi"]) and np.isnan(empty["gain_corrected"])


def test_false_break_retention_can_be_positive_against_an_estimated_old_beta():
    n, k, onset = 150, 5, 70
    x = np.where(np.arange(n) % 2, -0.02, 0.02)
    beta = np.array([1.0])
    y = x[:, None] * beta
    shape = (n, 1)
    long = (
        np.zeros(shape),
        np.full(shape, 0.5),
        np.full(shape, 0.0001),
        np.ones(shape),
    )
    recent = np.full(shape, 0.5)
    recent[onset] = 1.0
    short = (np.zeros(shape), recent, np.full(shape, 0.0001), np.ones(shape))
    flags = np.zeros(shape, bool)
    flags[onset + 1] = True
    frame, elig = break_sample(x, y, flags, long, short, k, 10, separated_events, beta)
    assert frame.day.tolist() == [onset]
    assert elig.sum() == n - 60 - k
    a = np.arange(2, 61)
    reg = 0.5 * x[onset + a] * np.exp2(-a / 10) / 0.01
    outcome = 0.5 * x[onset + a] / 0.01
    assert frame.score.iat[0] == pytest.approx(reg @ outcome)
    assert frame.energy.iat[0] == pytest.approx(reg @ reg)
    assert frame.truth_score.iat[0] == 0


@pytest.mark.parametrize("net", [0.0, 0.05, 0.30])
def test_thinning_only_removes_beta_events_and_preserves_future_draws(net):
    other = 0.18
    rng = np.random.default_rng(4729)
    coupled = CoupledArrivalStream(
        np.random.default_rng(4729), other + 0.30, other + net
    )
    for _ in range(500):
        old = rng.random()
        new = coupled.random()
        assert old == new
        if old < other + 0.30:
            marks = rng.random((1, 4))
            if new < other + net:
                np.testing.assert_array_equal(coupled.random((1, 4)), marks)
