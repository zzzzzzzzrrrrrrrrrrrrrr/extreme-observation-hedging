"""Verify that source-built fixed-market calibration reaches the public generator."""

from dataclasses import asdict
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from hedging.reference.methods.ew import ReferenceSettings
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.fixed_market import (
    FixedMarketFamily,
    JumpLaw,
    ScoreVol,
    load_frozen_law,
)
from hedging.simulation.methods.fixed_market.fit_shocks import StockShockFit


@pytest.fixture(scope="module")
def entry():
    path = Path(__file__).resolve().parents[1] / "scripts/calibrate_fixed_market.py"
    return runpy.run_path(str(path))


def test_training_residuals_use_prior_fit_and_full_market_clock(entry):
    x = np.array([0.01, -0.04, 0.02, -0.01, 0.03, 0.00])
    y = np.array([0.02, np.nan, -0.03, 0.04, -0.02, 0.08])
    cfg = ReferenceSettings(half_life=1.5, min_observations=2, shrinkage=0.25)
    expected = np.full(len(y), np.nan)
    for t in range(len(y)):
        past = np.flatnonzero(np.isfinite(y[:t]))
        if len(past) < cfg.min_observations or not np.isfinite(y[t]):
            continue
        weights = np.exp2(-(t - 1 - past) / cfg.half_life)
        mx, my = np.average([x[past], y[past]], axis=1, weights=weights)
        slope = np.sum(weights * (x[past] - mx) * (y[past] - my)) / np.sum(
            weights * (x[past] - mx) ** 2
        )
        shrunk = (1 - cfg.shrinkage) * slope + cfg.shrinkage
        expected[t] = y[t] - (my + shrunk * (x[t] - mx))
    actual = entry["reference_residuals"](x, y, cfg)
    np.testing.assert_allclose(actual, expected, equal_nan=True, atol=1e-13)
    # Independent stock histories share the market clock when nulls are fitted in batches.
    other = np.array([0.01, 0.03, np.nan, -0.02, 0.05, np.nan])
    batched = entry["reference_residuals"](x, np.column_stack([y, other]), cfg)
    np.testing.assert_allclose(batched[:, 0], expected, equal_nan=True, atol=1e-13)
    np.testing.assert_allclose(
        batched[:, 1], entry["reference_residuals"](x, other, cfg), equal_nan=True
    )


def test_new_freeze_drives_paired_paths_and_detects_mark_substitution(entry, tmp_path):
    vol = ScoreVol(0, 0.8, 0.1, 0.04, 5.0)
    jumps = JumpLaw(
        -2.0,
        2.0,
        (0.0, 0.0, 0.5),
        (0.0, 0.0, 0.0, 0.5, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.1, 0.5, 0.0, 0.0),
        (0.2, 0.4, 0.0, 0.0),
        (5.0, 0.8),
    )
    bg = {"B": asdict(vol), "jumps": asdict(jumps), "market_sd": 0.01}
    o = pd.DataFrame(
        {
            "amplitude": [-6.0, 5.0, -5.0, 6.0],
            "fraction": [0, 0, 0.2, 0.4],
            "subtype": [0, 0, 1, 1],
        }
    )
    episodes = pd.DataFrame(
        {
            "kind": ["short", "persistent", "persistent"],
            "raw": [-3.0, -2.0, 2.0],
            "amplitude": [-1.5, -1.0, 1.0],
        }
    )
    prior = {
        "V": {"rate": 0.002, "half": 3, "gain": 1},
        "short": {"rate": 0.001, "half": 2, "gain": 0.5},
        "persistent": {"rate": 0.002, "half": 10, "gain": 0.5},
    }
    final = {**prior, "short": {**prior["short"], "rate": 0.0}}
    marks = StockShockFit(
        o_marks=o,
        episode_marks=episodes,
        v_marks=pd.DataFrame({"kind": ["V"], "raw": [1.5], "amplitude": [1.5]}),
        o_fit={"samples": len(o), "incremental": 0.0},
        v2_episodes=prior,
        net_b_episodes=final,
        final_episodes=final,
        median_abs_b=1.0,
        null_guard_counts=[0, 0],
    )
    inputs = entry["write_law"](tmp_path, bg, marks)
    law = load_frozen_law(**inputs)
    dates = pd.bdate_range("2008-04-02", periods=50)
    market = pd.Series(0.01 * np.sin(np.arange(len(dates))), index=dates)
    generator = FixedMarketFamily(
        law, market, 0.75, 0.015, 30, previous_session=pd.Timestamp("2008-04-01")
    )
    request = FamilyRequest("calibration-test", 9, dict(N=1, O=2, V=3, B=4))
    (family,) = run_monte_carlo(generator, [request])
    observed = family.history.at_session_closes()
    for _, stock in observed.groupby("series_id"):
        np.testing.assert_array_equal(
            stock.sort_values("session").market_excess, market
        )
    truth = family.truth
    assert set(truth.mechanism) == set(request.path_ids)
    onset = truth.loc[truth.session.eq(dates[30])].set_index("mechanism")
    assert (
        not onset.loc["N", "shock_start"]
        and onset.loc[["O", "V", "B"], "shock_start"].all()
    )
    assert abs(onset.loc["B", "true_beta"] - 0.75) == pytest.approx(1.0)
    assert onset.loc["V", "residual_multiplier"] == pytest.approx(np.sqrt(2.5))

    # A different, valid mark table must fail even though its schema is unchanged.
    o.assign(amplitude=o.amplitude + 0.25).to_parquet(inputs["o_marks"], index=False)
    with pytest.raises(ValueError, match="digest"):
        load_frozen_law(**inputs)
