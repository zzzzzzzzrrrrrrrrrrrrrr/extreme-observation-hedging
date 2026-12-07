"""Step 8 numerical and information-time oracles on generated fixtures."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.features.methods.causal import FeatureSettings, build_features
from hedging.models.methods.step8_features import (
    BASE_FEATURES,
    BO_FEATURES,
    BV_FEATURES,
    bswa_beta,
    robust_wls_beta,
    rolling_ols_beta,
    step8_features,
)
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference


features_from_reference = run_path(
    str(Path(__file__).resolve().parents[1] / "notebooks/step8_observables.py")
)["features_from_reference"]


def regression_reference(x, y):
    days = np.arange(len(x))
    stocks = pd.DataFrame(
        dict(
            series_id="s",
            session=days,
            available_at=days,
            excess_return=y,
            status="observed",
            is_terminal=False,
        )
    )
    stock = stocks.dropna(subset=["excess_return"])
    market = stocks.drop(columns=["series_id", "is_terminal"]).assign(excess_return=x)
    history = prepare_observations(
        TradingCalendar(days, previous_session=-1), ["s"], stock, market, market_id="m"
    )
    selection = PairSelection(
        stock_terminal=True,
        stock_unknown=True,
        market_terminal=True,
        market_unknown=True,
    )
    return estimate_reference(
        history,
        ReferenceSettings(half_life=126, min_observations=20, shrinkage=0.1),
        residual_selection=selection,
        update_selection=selection,
        start=days[0],
        end=days[-1],
    )


def test_original_columns_prefix_invariance_and_lagged_reference():
    rng = np.random.default_rng(231)
    x = rng.normal(0, 0.018, 135)
    y = 0.001 + 1.2 * x + rng.normal(0, 0.02, len(x))
    ref = regression_reference(x, y)
    original = build_features(
        ref,
        FeatureSettings(
            lookback_sessions=20,
            min_periods=20,
            fast_half_life=21,
            slow_half_life=126,
            event_threshold=3,
            beta_shrinkage=0,
        ),
    )
    full = features_from_reference(ref)
    assert_frame_equal(full[["series_id", "session", *BASE_FEATURES]], original)
    # Recompute after a future shock and require that all features and every
    # benchmark, including iterative WLS, retain their original historical values.
    y[114:] += 0.15
    changed = features_from_reference(regression_reference(x, y))
    assert_frame_equal(full.iloc[:114], changed.iloc[:114])
    assert full.at[114, "beta_before"] == changed.at[114, "beta_before"]
    assert (
        full.at[114, "standardized_residual"]
        != changed.at[114, "standardized_residual"]
    )
    assert len(set((*BASE_FEATURES, *BO_FEATURES, *BV_FEATURES))) == 25
    with pytest.raises(ValueError, match="matching keys"):
        step8_features(ref.rows, base=original.iloc[::-1])


def test_window_oracles_and_gap_behavior():
    rng = np.random.default_rng(972)
    x = rng.normal(0, 0.014, 154)
    y = 0.002 + 0.7 * x + rng.normal(0, 0.019, len(x))
    y[129] = np.nan
    ref = regression_reference(x, y)
    z = features_from_reference(ref, include_robust=False)
    k, t = 5, 125
    idx = np.arange(t - k + 1, t + 1)
    design = np.c_[np.ones(k), x[idx]]
    a, b = np.linalg.lstsq(design, y[idx], rcond=None)[0]
    err = y[idx] - a - b * x[idx]
    se = np.sqrt((err @ err) / (k - 2) * np.linalg.inv(design.T @ design)[1, 1])
    delta = b - ref.rows.at[idx[0], "beta_before"]
    u = z.standardized_residual.to_numpy()
    e = ref.rows.residual.to_numpy()
    assert z.at[t, "abs_delta_beta_5"] == pytest.approx(abs(delta))
    assert z.at[t, "local_slope_abs_t_5"] == pytest.approx(abs(delta / se))
    assert z.at[t, "abs_product_sum_5"] == pytest.approx(abs(u[idx] @ x[idx]))
    assert z.at[t, "market_energy_5"] == pytest.approx(x[idx] @ x[idx])
    assert z.at[t, "product_sign_agreement_5"] == pytest.approx(
        abs(np.sign(u[idx] * x[idx]).mean())
    )
    assert z.at[t, "market_residual_corr_5"] == pytest.approx(
        np.corrcoef(x[idx], e[idx])[0, 1]
    )
    bp = np.abs(e[1:] * e[:-1])
    assert z.at[t, "bipower_sd_ratio_5_60"] == pytest.approx(
        np.sqrt(bp[t - 4 : t].mean() / bp[t - 59 : t].mean())
    )
    assert z.at[t, "next_day_reversal_ratio"] == pytest.approx(-u[t] / u[t - 1])
    assert z.at[t, "market_downside_stress"] == float(
        x[t] < -2 * np.std(x[t - 20 : t], ddof=1)
    )
    assert np.isnan(z.at[130, "next_day_reversal_ratio"])
    assert np.isnan(z.at[133, "abs_delta_beta_5"])
    assert np.isfinite(z.at[134, "abs_delta_beta_5"])


def test_welch_published_weighted_fit_and_rolling_support():
    # Positive/negative and zero market days, missing observations and a true
    # calendar gap distinguish clipping y/x, fixed truncation and compressed age.
    x = pd.Series(np.tile([0.012, -0.023, 0.0, 0.017, -0.009], 15))
    y = pd.Series(np.sin(np.arange(len(x))) * 0.108)
    y.iloc[61:69] = np.nan
    keep = y.notna()
    capped = np.clip(
        y[keep],
        np.minimum(-2 * x[keep], 4 * x[keep]),
        np.maximum(-2 * x[keep], 4 * x[keep]),
    )
    design = np.c_[np.ones(keep.sum()), x[keep]]
    w = np.exp(-(2 / 256) * (len(x) - 1 - np.arange(len(x))[keep]))
    expected = np.linalg.lstsq(
        design * np.sqrt(w[:, None]), capped * np.sqrt(w), rcond=None
    )[0][1]
    assert bswa_beta(x, y).iat[-1] == pytest.approx(expected)
    assert np.isnan(bswa_beta(x, y).iat[58])
    assert np.isnan(rolling_ols_beta(x, y, window=60, min_pairs=60).iat[-1])


def test_resistant_beta_ignores_off_line_leverage_and_keeps_on_line_leverage():
    x = pd.Series(np.linspace(-0.045, 0.05, 252))
    noise = np.sin(np.arange(len(x)) * 1.8) * 0.0009
    y = 0.003 + 1.2 * x + noise
    x.iat[-1], y.iat[-1] = 0.32, -0.7
    assert robust_wls_beta(x, y).iat[-1] == pytest.approx(1.2, abs=0.012)
    assert abs(rolling_ols_beta(x, y).iat[-1] - 1.2) > 0.5
    y.iat[-1] = 0.003 + 1.2 * x.iat[-1]
    assert robust_wls_beta(x, y).iat[-1] == pytest.approx(1.2, abs=0.012)
    assert np.isnan(robust_wls_beta(pd.Series(np.ones(65) * 0.01), y.iloc[:65]).iat[-1])
