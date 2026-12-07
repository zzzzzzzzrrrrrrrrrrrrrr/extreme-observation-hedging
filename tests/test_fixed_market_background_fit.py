import numpy as np
import pandas as pd
import pytest

from hedging.simulation.methods.fixed_market.background import JumpLaw, ScoreVol
from hedging.simulation.methods.fixed_market.fit_background import fit_background


def test_training_support_and_two_pass_jump_cutoff(monkeypatch):
    """Pin the estimator inputs and the boundary between ordinary and jump updates."""
    sessions = pd.bdate_range("2006-01-03", periods=202)
    t = np.arange(len(sessions), dtype=float)
    market = (t - 91) / 10_000
    residuals = np.column_stack([1 + t, t[::-1] - 45, t])
    residuals[:2, 1] = np.nan
    residuals[:3, 2] = np.nan
    expected = residuals[:, :2] / np.nanstd(residuals[:, :2], axis=0, ddof=1)
    market_sd = np.std(market, ddof=1)
    trailing_variance = [
        np.mean(
            np.r_[
                np.full(max(0, 20 - j), market_sd**2), market[max(0, j - 20) : j] ** 2
            ]
        )
        for j in range(len(t))
    ]
    market_z = market / np.sqrt(trailing_variance)
    spill = np.clip(np.log(np.sqrt(trailing_variance) / market_sd), -3, 3)
    # The pilot scales by sample SD but does not center each stock path.
    first = ScoreVol(0, 0.8, 0, 0, 5)
    second = ScoreVol(-0.1, 0.8, 0.02, 0.01, 5)
    expected_cut = np.nanquantile(np.abs(expected), 0.95)
    jumps = JumpLaw(0, expected_cut, (0, 0.4, 0), (0, 0.2, 0, 0, 0, 0), (), (), (), ())
    calls = []

    def fit_vol(y, s, jump_mask=None):
        np.testing.assert_allclose(y, expected)
        np.testing.assert_allclose(s, spill, atol=1e-12)
        calls.append(jump_mask)
        if jump_mask is None:
            return first, ["first"]
        np.testing.assert_array_equal(jump_mask, np.abs(expected) > expected_cut)
        return second, ["second"]

    def fit_jump(z, m, s, cutoff):
        assert cutoff == pytest.approx(expected_cut)
        np.testing.assert_allclose(
            z, second.filtered(expected, spill, cutoff=expected_cut)
        )
        np.testing.assert_allclose(m, market_z)
        return jumps, {"stock_clock": ["jump"]}

    monkeypatch.setattr(ScoreVol, "fit", staticmethod(fit_vol))
    monkeypatch.setattr(JumpLaw, "fit", staticmethod(fit_jump))
    fit = fit_background(sessions, market, residuals)
    assert len(calls) == 2
    assert (fit.training_names, fit.training_rows) == (2, 402)
    assert fit.market_sd == pytest.approx(market_sd)
    assert fit.convergence == {"A": ["first"], "B": ["second"], "stock_clock": ["jump"]}
    assert fit.as_record()["jumps"]["cutoff"] == pytest.approx(expected_cut)


def test_refuse_out_of_training_dates_before_any_fit():
    sessions = pd.bdate_range("2009-12-30", periods=3)
    with pytest.raises(ValueError, match="training sessions"):
        fit_background(sessions, np.ones(3), np.ones((3, 1)))
