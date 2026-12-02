"""Mathematical and causal contracts of the per-close reference and features."""

from dataclasses import replace

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.features import FEATURE_COLUMNS
from hedging.features.methods.causal import FeatureSettings, build_features
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference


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
    # Two lifetime updates are not two consecutive updates: mass is 1.25 < 1.5.
    assert rows.at[3, "after_status"] == "insufficient_recent_history"
    assert pd.isna(rows.at[3, "beta_after"])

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
    assert ref.loc[3:, "residual_status"].tolist() == ["measured", "prior_unavailable"]
    assert ref.loc[3:, "update_status"].tolist() == [
        "excluded_by_rule",
        "excluded_by_rule",
    ]
    # The excluded observation can be measured with the supported prior, but
    # cannot replenish the mass needed to publish the next estimate.
    assert ref.at[3, "beta_before"] == ref.at[2, "beta_after"]
    assert ref.loc[3:, "beta_after"].isna().all()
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
    # The missing session 7 also leaves unsupported priors at 8 and 9.
    # Only the (5,6) residual pair remains; min_periods=2 is not met.
    assert e.loc[[8, 9]].isna().all()
    assert pd.isna(z.loc[9, "residual_lag1_corr"])
    assert z.loc[9, "market_residual_product"] == pytest.approx(0.03 * e.loc[10])
    # An unrelated artifact column accidentally attached to the reference cannot
    # expand the operational feature schema or change a value.
    extra = replace(ref, rows=ref.rows.assign(true_beta=1e5, mechanism="B"))
    extra.rows.attrs["diagnostic"] = "B"
    published = build_features(extra, FEATURES)
    assert_frame_equal(z, published)
    assert "diagnostic" not in published.attrs
    assert extra.rows.attrs["diagnostic"] == "B"


def test_restored_reference_rows_cannot_change_lags_or_compress_a_session():
    ref = fit(observations([0, 0.01, 0.04, -0.02], [0, 0.02, 0.03, -0.01]))
    reverse = replace(ref, rows=ref.rows.iloc[::-1])
    assert_frame_equal(build_features(ref, FEATURES), build_features(reverse, FEATURES))
    with pytest.raises(ValueError, match="each expected session"):
        build_features(replace(ref, rows=ref.rows.drop(index=1)), FEATURES)


@pytest.mark.parametrize("half_life, minimum", [(1, 2), (63, 60), (126, 20)])
def test_complete_minimum_has_exact_original_onset_and_prior_shift(half_life, minimum):
    i = np.arange(minimum + 3)
    x = 0.01 * np.sin(i + 0.1)
    y = 1.4 * x + 0.003 * np.cos(0.7 * i)
    settings = ReferenceSettings(
        half_life=half_life, min_observations=minimum, shrinkage=0.1
    )
    result = fit(observations(x, y), settings=settings)
    rows = result.rows
    assert rows.after_status.iloc[: minimum - 1].eq("insufficient_history").all()
    assert rows.after_status.iloc[minimum - 1 :].eq("ready").all()
    assert rows.prior_status.iloc[:minimum].eq("insufficient_history").all()
    assert rows.prior_status.iloc[minimum:].eq("ready").all()
    assert result.specification.method_id == "ew-intercept-shrinkage/v2"
    assert result.specification.parameters["readiness"] == "complete-minimum-ew-mass/v1"


def test_gap_readiness_uses_explicit_calendar_mass_and_preserves_supported_fits():
    i = np.arange(120)
    x = 0.01 * np.sin(i + 0.1)
    y = 1.4 * x + 0.003 * np.cos(0.7 * i)
    used = (i < 20) | (i >= 100)
    y[~used] = np.nan
    settings = ReferenceSettings(half_life=3, min_observations=4, shrinkage=0.1)
    result = fit(observations(x, y), settings=settings)
    rows = result.rows
    cutoff = sum(2 ** (-age / 3) for age in range(4))
    # Independent batch weights, rather than another recurrence/EWM call.
    mass = np.array(
        [sum(2 ** (-(t - j) / 3) for j in range(t + 1) if used[j]) for t in i]
    )
    ready = (used.cumsum() >= 4) & (mass >= cutoff)
    np.testing.assert_array_equal(rows.after_status.eq("ready"), ready)
    np.testing.assert_array_equal(
        rows.prior_status.eq("ready"), np.r_[False, ready[:-1]]
    )
    np.testing.assert_array_equal(rows.update_count, used.cumsum())
    np.testing.assert_array_equal(rows.update_applied, used)
    assert not ready[100:103].any() and ready[103]
    assert rows.loc[100:103, "residual"].isna().all()
    assert np.isfinite(rows.loc[104, "residual"])
    for t in np.flatnonzero(ready):
        admitted = np.flatnonzero(used[: t + 1])
        a, b, scale, se = batch_fit(
            x[admitted], y[admitted], 2 ** (-(t - admitted) / 3), 0.1
        )
        np.testing.assert_allclose(
            rows.loc[t, ["alpha_after", "beta_after", "scale_after"]].astype(float),
            [a, b, scale],
            atol=1e-12,
        )
        if t + 1 < len(rows):
            assert rows.loc[t + 1, "beta_se_before"] == pytest.approx(se, abs=1e-12)
    assert (
        rows.loc[~ready, ["alpha_after", "beta_after", "scale_after"]]
        .isna()
        .all()
        .all()
    )
    # Future changes cannot affect either support or any earlier published statistic.
    changed_x, changed_y = x.copy(), y.copy()
    changed_x[110:] += 0.2
    changed_y[110:] -= 0.3
    changed = fit(observations(changed_x, changed_y), settings=settings)
    assert_frame_equal(result.rows.iloc[:110], changed.rows.iloc[:110])
    assert_frame_equal(
        build_features(result, FEATURES).iloc[:110],
        build_features(changed, FEATURES).iloc[:110],
    )


def test_excluded_update_and_missing_pair_have_identical_support_not_measurement():
    i = np.arange(12)
    x = 0.01 * np.sin(i + 0.1)
    y = 1.4 * x + 0.003 * np.cos(0.7 * i)
    flags = [False] * 6 + [None] * 4 + [False] * 2
    update = replace(INCLUDE, stock_unknown=False)
    excluded = fit(observations(x, y, exits=flags), update=update)
    missing_y = y.copy()
    missing_y[6:10] = np.nan
    missing = fit(observations(x, missing_y), update=update)
    fields = [
        "alpha_before",
        "beta_before",
        "scale_before",
        "beta_se_before",
        "alpha_after",
        "beta_after",
        "scale_after",
        "prior_status",
        "after_status",
        "update_count",
        "update_applied",
    ]
    assert_frame_equal(excluded.rows[fields], missing.rows[fields])
    assert excluded.rows.loc[6, "residual_status"] == "measured"
    assert missing.rows.loc[6, "residual_status"] == "unavailable_pair"
    assert excluded.rows.loc[6:9, "update_status"].eq("excluded_by_rule").all()


def test_fast_and_slow_features_each_require_their_own_complete_minimum_mass():
    i = np.arange(30)
    x = 0.01 * np.sin(i + 0.1)
    y = 1.4 * x + 0.003 * np.cos(0.7 * i)
    used = (i < 12) | (i >= 17)
    y[~used] = np.nan
    result = fit(observations(x, y), settings=replace(FIT, half_life=63))
    feature = replace(FEATURES, min_periods=3, fast_half_life=1, slow_half_life=6)
    values = build_features(result, feature).fast_minus_slow_beta
    expected = [np.nan]
    slow_only = False
    for t in i[:-1]:
        admitted = np.flatnonzero(used[: t + 1])
        slopes = []
        for half_life in (1, 6):
            weights = 2 ** (-(t - admitted) / half_life)
            cutoff = sum(2 ** (-age / half_life) for age in range(3))
            if len(admitted) >= 3 and weights.sum() >= cutoff - 1e-14:
                slopes.append(batch_fit(x[admitted], y[admitted], weights, 0.1)[1])
            else:
                slopes.append(np.nan)
        slow_only |= np.isnan(slopes[0]) and np.isfinite(slopes[1])
        expected.append(slopes[0] - slopes[1])
    assert slow_only, "The fixture must distinguish the two support thresholds."
    np.testing.assert_allclose(values, expected, atol=1e-12, equal_nan=True)


def test_independent_reference_restricts_access_and_retains_partial_diagnostics():
    from hedging.reference import ReferenceResult, ReferenceSpecification

    history = observations([0.1] * 6, [0.2] * 6, releases=[1, 2, 5, 4, 5, 6])
    rows = pd.DataFrame(
        {"series_id": ["s", "s"], "session": [4, 2], "diagnostic": [None, 7]}
    )
    ref = ReferenceResult(
        rows,
        history,
        2,
        4,
        ReferenceSpecification("independent/v1", {}),
        INCLUDE,
        INCLUDE,
        next_session=5,
    )
    assert_frame_equal(ref.rows, rows)
    assert ref.source_history.calendar.sessions.to_list() == [2, 3, 4]
    assert ref.next_session == 5
    visible = ref.source_history.at_close(4).set_index("session")
    assert visible.at[3, "stock_status"] == "absent"
    for outside in (1, 5):
        with pytest.raises(ValueError, match="Outside"):
            ref.source_history.at_close(outside)
    for invalid in (
        rows.assign(session=[5, 2]),
        rows.assign(series_id=["another", "s"]),
        rows.assign(session=[2, 2]),
    ):
        with pytest.raises(ValueError, match="authorized"):
            replace(ref, rows=invalid)
    with pytest.raises(ValueError, match="next_session"):
        replace(ref, source_history=history, next_session=6)
