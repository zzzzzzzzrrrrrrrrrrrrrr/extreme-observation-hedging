"""Mathematical and causal contracts of the per-close reference and features."""

from dataclasses import replace

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.reference import (
    ENGINEERED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FeatureSettings,
    ReferenceSettings,
    build_engineered_features,
    build_features,
    estimate_reference,
)


INCLUDE = PairSelection(
    stock_terminal=True, stock_unknown=True, market_terminal=True, market_unknown=True
)
FIT = ReferenceSettings(half_life=1, min_observations=2, shrinkage=0.25)
FEATURES = FeatureSettings(
    lookback_sessions=4,
    min_periods=2,
    fast_half_life=1,
    slow_half_life=3,
    event_threshold=1,
    beta_shrinkage=0.1,
)


def observations(x, y, *, releases=None, exits=None):
    sessions = np.arange(1, len(x) + 1)
    stock = pd.DataFrame(
        {
            "series_id": "s",
            "session": sessions,
            "status": "observed",
            "excess_return": y,
            "available_at": sessions if releases is None else releases,
            "is_terminal": False if exits is None else exits,
        }
    ).dropna(subset=["excess_return"])
    market = pd.DataFrame(
        dict(
            session=sessions, status="observed", excess_return=x, available_at=sessions
        )
    )
    return prepare_observations(
        TradingCalendar(sessions, previous_session=0),
        ["s"],
        stock,
        market,
        market_id="m",
    )


def fit(history, *, start=1, end=None, settings=FIT, measure=INCLUDE, update=INCLUDE):
    return estimate_reference(
        history,
        settings,
        start=start,
        end=history.calendar.sessions[-1] if end is None else end,
        residual_selection=measure,
        update_selection=update,
    )


def batch_fit(x, y, weights, shrink):
    """Independent weighted design matrix and conditional slope-error formula."""
    X = np.column_stack((np.ones(len(x)), x))
    w = np.asarray(weights, dtype=float)
    w /= w.sum()
    # Each row contains its influence on the intercept and slope, conditional on X.
    influence = np.linalg.solve(X.T @ (w[:, None] * X), X.T * w)
    beta = (1 - shrink) * (influence @ y)[1] + shrink
    alpha = w @ (y - beta * x)
    rms = np.sqrt(w @ ((y - alpha - beta * x) ** 2))
    slope_se = (1 - shrink) * np.linalg.norm(influence[1]) * rms
    return alpha, beta, rms, slope_se


def test_calendar_weights_shrunk_intercept_scale_and_out_of_sample_residual():
    # Sessions 1, 3 and 4 have unnormalized weights 1,4,8 at close 4.
    # Compressing out session 2 would instead assign the first weight 2.
    history = observations(
        [0.01, 0.30, 0.04, -0.02, 0.005], [0.03, None, 0.07, -0.02, 0.01]
    )
    reference = fit(history)
    rows = reference.rows.set_index("session")
    x, y = np.array([0.01, 0.04, -0.02]), np.array([0.03, 0.07, -0.02])
    a, b, rms, std_error = batch_fit(x, y, [1, 4, 8], FIT.shrinkage)
    np.testing.assert_allclose(
        rows.loc[4, ["alpha_after", "beta_after", "scale_after"]].astype(float),
        [a, b, rms],
    )
    np.testing.assert_allclose(
        rows.loc[
            5, ["alpha_before", "beta_before", "scale_before", "beta_se_before"]
        ].astype(float),
        [a, b, rms, std_error],
    )
    assert rows.at[5, "residual"] == pytest.approx(0.01 - a - b * 0.005)
    assert rows.at[2, "residual_status"] == "unavailable_pair"
    assert rows.at[2, "update_count"] == 1
    assert rows.at[3, "residual_status"] == "prior_unavailable"
    assert rows.at[3, "after_status"] == "ready"

    features = build_features(reference, FEATURES).set_index("session")
    beta_by_speed = [
        batch_fit(x, y, 0.5 ** (np.array([3, 1, 0]) / speed), FEATURES.beta_shrinkage)[
            1
        ]
        for speed in (FEATURES.fast_half_life, FEATURES.slow_half_life)
    ]
    assert features.at[5, "fast_minus_slow_beta"] == pytest.approx(
        beta_by_speed[0] - beta_by_speed[1]
    )
    assert features.at[5, "market_volatility"] == pytest.approx(
        np.std([0.01, 0.30, 0.04, -0.02], ddof=1)
    )


def test_separate_rules_can_measure_without_update_or_update_without_measurement():
    h = observations(
        [0.0, 0.04, 0.02, 0.04],
        [0, 0.06, 0.4, -0.8],
        exits=[False, False, None, True],
    )
    exclude = replace(INCLUDE, stock_unknown=False, stock_terminal=False)
    ref = fit(h, update=exclude).rows.set_index("session")
    assert ref.loc[3:, "residual_status"].tolist() == ["measured", "measured"]
    assert ref.loc[3:, "update_status"].tolist() == [
        "excluded_by_rule",
        "excluded_by_rule",
    ]
    np.testing.assert_allclose(ref.loc[3:, "beta_after"], ref.at[2, "beta_after"])
    rev = fit(h, measure=exclude).rows.set_index("session")
    assert rev.loc[3:, "residual"].isna().all()
    assert rev.loc[3:, "residual_status"].tolist() == [
        "excluded_by_rule",
        "excluded_by_rule",
    ]
    assert rev.loc[3:, "update_applied"].all()
    assert rev.at[4, "update_count"] == 4


def test_changed_future_late_release_and_forbidden_initialization_are_isolated():
    x = [0.04, -0.04, 0.02, 0.03, -0.01, 0.015, -0.02]
    y = [0.05, -0.03, 0.02, 0.04, -0.02, 0.01, -0.03]
    changed = [0.9, 0.8, 0.02, 0.04, -0.02, 0.5, -0.6]
    # The large second return is first released on day 4. It is never replayed
    # as a day-2 update. Day 1 is outside the permitted initialization history.
    releases = [1, 4, 3, 4, 5, 6, 7]
    a = fit(observations(x, y, releases=releases), start=2)
    b = fit(observations(x, changed, releases=releases), start=2, end=5)
    assert_frame_equal(a.rows[a.rows.session <= 5], b.rows)
    assert_frame_equal(
        build_features(a, FEATURES).iloc[:4], build_features(b, FEATURES)
    )
    assert a.rows.loc[0, "stock_status"] == "absent"
    assert a.rows.loc[0, "update_count"] == 0
    assert a.rows.loc[1, "update_count"] == 1
    with pytest.raises(ValueError):
        fit(a.source_history, start=4, end=3)


def test_standardization_needs_positive_prior_scale_and_threshold_is_strict():
    h = observations([0.0, 0.02, 0.01, 0.04, 0.05], [0.01, 0.05, 0.03, 0.2, 0.07])
    result = fit(h, settings=replace(FIT, shrinkage=0.0))
    z = build_features(result, FEATURES)
    # y = .01 + 2*x through close 3. The large close-4 innovation is real,
    # but the perfect prior fit cannot supply a positive denominator.
    assert result.rows.loc[3, "scale_before"] == 0
    assert result.rows.loc[3, "residual"] == pytest.approx(0.11)
    assert pd.isna(z.loc[3, "standardized_residual"])
    assert pd.isna(z.loc[3, "is_extreme"])
    threshold = abs(result.rows.loc[4, "residual"] / result.rows.loc[4, "scale_before"])
    assert not build_features(result, replace(FEATURES, event_threshold=threshold)).loc[
        4, "is_extreme"
    ]
    below = np.nextafter(threshold, 0.0)
    assert build_features(result, replace(FEATURES, event_threshold=below)).loc[
        4, "is_extreme"
    ]


def test_lag_features_use_adjacent_past_sessions_and_exclude_truth():
    h = observations(
        [0, 0.02, 0.01, -0.02, 0.015, 0.04, -0.01, 0, 0.02, 0.03],
        [-0.025, 0.03, -0.01, 0.02, 0.03, 0.01, None, -0.02, 0.04, 0.01],
    )
    ref = fit(h)
    z = build_features(ref, FEATURES)
    assert list(z.columns) == ["series_id", "session", *FEATURE_COLUMNS]
    e = ref.rows.set_index("session").residual
    # At 7, past pair ends 3..6; only (3,4), (4,5), (5,6) have two residuals.
    expected = np.corrcoef(e.loc[[3, 4, 5]], e.loc[[4, 5, 6]])[0, 1]
    assert z.loc[6, "residual_lag1_corr"] == pytest.approx(expected)
    # At 10 the missing session 7 breaks both adjacent pairs around it.
    pair_corr = np.corrcoef(e.loc[[5, 8]], e.loc[[6, 9]])[0, 1]
    assert z.loc[9, "residual_lag1_corr"] == pytest.approx(pair_corr)
    assert z.loc[9, "market_residual_product"] == pytest.approx(0.03 * e.loc[10])
    # An unrelated artifact column accidentally attached to the reference cannot
    # expand the operational feature schema or change a value.
    extra = replace(ref, rows=ref.rows.assign(true_beta=1e5, mechanism="B"))
    assert_frame_equal(z, build_features(extra, FEATURES))


def test_restored_reference_rows_cannot_change_lags_or_compress_a_session():
    ref = fit(observations([0, 0.01, 0.04, -0.02], [0, 0.02, 0.03, -0.01]))
    reverse = replace(ref, rows=ref.rows.iloc[::-1])
    assert_frame_equal(build_features(ref, FEATURES), build_features(reverse, FEATURES))
    with pytest.raises(ValueError, match="each expected session"):
        build_features(replace(ref, rows=ref.rows.drop(index=1)), FEATURES)


def test_engineered_features_have_known_units_windows_and_signal_time():
    rng = np.random.default_rng(104)
    x = rng.normal(0, 0.012, 280)
    x[::13] = 0
    y = 0.003 + np.where(x > 0, 1.5, 0.45) * x + rng.normal(0, 0.008, len(x))
    spec = replace(FEATURES, lookback_sessions=20, min_periods=20)
    ref = fit(observations(x, y))
    z = build_engineered_features(ref, spec)
    assert_frame_equal(
        z.loc[:, ["series_id", "session", *FEATURE_COLUMNS]], build_features(ref, spec)
    )
    names = ENGINEERED_FEATURE_COLUMNS[len(FEATURE_COLUMNS) :]
    assert list(z.columns[-10:]) == list(names)
    t = 211  # numpy row index; session t+1
    r = ref.rows.reset_index(drop=True)
    u = (r.residual / r.scale_before).to_numpy()

    def rms(a):
        return np.sqrt(np.mean(a * a))

    e = r.residual.to_numpy()
    prod = np.array(
        [x[k] / x[k - 20 : k].std(ddof=1) * u[k] for k in range(t - 9, t + 1)]
    )

    def paired(window):
        return x[t + 1 - window : t + 1], y[t + 1 - window : t + 1]

    xx, yy = paired(126)

    def conditional(mask):
        return np.linalg.lstsq(
            np.c_[np.ones(mask.sum()), xx[mask]], yy[mask], rcond=None
        )[0][1]

    expected = [
        rms(e[t - 5 : t]) / r.scale_before.iloc[t],
        rms(e[t - 20 : t]) / r.scale_before.iloc[t],
        rms(e[t - 5 : t]) / rms(e[t - 20 : t]),
        np.mean(prod[-5:]),
        np.mean(prod),
        abs(x[t]) / x[t - 20 : t].std(ddof=1),
        max(abs(u[t - 4 : t + 1])) / rms(u[t - 4 : t + 1]),
        np.corrcoef(*paired(20))[0, 1] ** 2 - np.corrcoef(xx, yy)[0, 1] ** 2,
        conditional(xx > 0),
        conditional(xx < 0),
    ]
    np.testing.assert_allclose(
        z.loc[t, list(names)].to_numpy(dtype=float), expected, rtol=1e-9
    )
    # Alter the actual stock AND market returns strictly after t and redo the fit from scratch.
    x1, y1 = x.copy(), y.copy()
    x1[t + 1 :] *= -1.8
    y1[t + 1 :] += 0.08
    later = build_engineered_features(fit(observations(x1, y1)), spec)
    assert_frame_equal(z.iloc[: t + 1], later.iloc[: t + 1], check_exact=True)
    # Same-unit rescaling preserves all ten features.
    scaled = build_engineered_features(fit(observations(2 * x, 2 * y)), spec)
    np.testing.assert_allclose(
        z.loc[t:, list(names)], scaled.loc[t:, list(names)], rtol=1e-8, atol=1e-12
    )
    # The sign-specific slope uses a calendar window and rejects insufficient support.
    x2 = abs(x)
    x2[t - 18 : t + 1] = -abs(x[t - 18 : t + 1])
    z2 = build_engineered_features(fit(observations(x2, y)), spec)
    assert pd.isna(z2.at[t, "downside_beta_126"]) and np.isfinite(
        z2.at[t, "upside_beta_126"]
    )
    y2 = y.copy()
    y2[t] += 0.2
    at_close = build_engineered_features(fit(observations(x, y2)), spec)
    np.testing.assert_array_equal(
        at_close.loc[t, list(names[:3])], z.loc[t, list(names[:3])]
    )
    assert not np.isclose(
        at_close.at[t, "std_mkt_resid_prod_5d"], z.at[t, "std_mkt_resid_prod_5d"]
    )
