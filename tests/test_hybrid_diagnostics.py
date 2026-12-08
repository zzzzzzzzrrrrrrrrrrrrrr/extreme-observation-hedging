"""Synthetic oracles for paired background diagnostics and their fixed support."""

import numpy as np
import pandas as pd
import pytest

from hedging.evaluation.background import diagnose_group, summarize_background


def _frame(raw, standardized=None):
    n, k = raw.shape
    return pd.DataFrame(
        {
            "session": np.repeat(np.arange(n), k),
            "series_id": np.tile(np.arange(k), n),
            "residual": raw.ravel(),
            "standardized_residual": (
                raw if standardized is None else standardized
            ).ravel(),
        }
    )


def _fixture(seed=1, n=100):
    rng = np.random.default_rng(seed)
    real = rng.normal(size=(n, 1)) + 0.3 * rng.normal(size=(n, 10))
    alternative = rng.normal(size=(n, 10))
    pressure = pd.Series(np.arange(n) == 0, index=np.arange(n))
    return real, alternative, pressure


def _diagnose(group, real, a, h, pressure, *, min_pairs=60):
    return diagnose_group(
        group,
        {"real": _frame(real), "A": _frame(a), "H": _frame(h)},
        np.arange(len(real)),
        pressure,
        min_pairs=min_pairs,
    )


def _summarize(items, *, draws=39):
    groups = [item["metrics"].group_id.iloc[0] for item in items]
    return summarize_background(
        pd.concat([item["metrics"] for item in items], ignore_index=True),
        numerical_checks=pd.DataFrame(
            {"group_id": groups, "check": "post_mapping_finite", "passed": True}
        ),
        draws=draws,
        seed=8,
    )


def test_identical_backgrounds_have_zero_error_but_do_not_pass_improvement_gate():
    items = []
    for group in range(2):
        real, _, pressure = _fixture(group)
        item = _diagnose(group, real, real, real, pressure)
        assert item["metrics"].status.eq("available").all()
        assert item["metrics"].error.eq(0).all()
        assert len(item["coverage"].query('metric == "residual_corr_rmse"')) == 45
        pressure_coverage = item["coverage"].query(
            'metric == "pressure_tail_increment"'
        )
        assert pressure_coverage.pressure_observations.eq(1).all()
        items.append(item)
    result = _summarize(items)
    assert result["intervals"]["upper"].eq(0).all()
    assert result["gate"]["decision"] == "inconclusive"


def test_h_equals_real_improves_and_opposite_stock_scale_errors_do_not_cancel():
    items = []
    for group in range(3):
        real, alternative, pressure = _fixture(group)
        items.append(_diagnose(group, real, alternative, real, pressure))
    result = _summarize(items)
    assert result["gate"]["decision"] == "proceed_to_downstream"
    assert result["intervals"].H_error.eq(0).all()
    real, _, pressure = _fixture()
    scaled = real * np.array([2.0] * 5 + [0.5] * 5)
    item = _diagnose("scale", real, scaled, real, pressure)
    error = (
        item["metrics"]
        .query('metric == "residual_scale" and method == "A"')
        .error.iloc[0]
    )
    assert error == pytest.approx(np.log(2))


def test_calendar_acf_keeps_gaps_and_applies_sixty_pairs_to_each_lag():
    real, _, pressure = _fixture(n=150)
    real[1::2] = np.nan
    item = _diagnose("gaps", real, real, real, pressure)
    coverage = item["coverage"].query('metric == "abs_residual_acf_lag1"')
    assert coverage.valid_pairs.eq(0).all()
    assert item["metrics"].query('metric == "abs_residual_acf_lag1"').error.isna().all()
    assert (
        item["metrics"]
        .query('metric == "abs_residual_acf_lag20"')
        .status.eq("available")
        .all()
    )
    for n, expected in ((79, "unscoreable"), (80, "available")):
        real, _, pressure = _fixture(n=n)
        item = _diagnose(n, real, real, real, pressure)
        scored = item["metrics"].query('metric == "abs_residual_acf_lag20"')
        assert scored.status.eq(expected).all()


def test_joint_tails_require_same_complete_dates_not_only_marginal_rates():
    real, _, pressure = _fixture()
    z = np.zeros_like(real)
    z[0, :2] = 4
    a_z = np.zeros_like(real)
    a_z[0, 0] = a_z[1, 1] = 4
    item = diagnose_group(
        "joint",
        {"real": _frame(real, z), "A": _frame(real, a_z), "H": _frame(real, z)},
        np.arange(len(real)),
        pressure,
    )
    errors = item["metrics"].query('method == "A"').set_index("metric").error
    assert errors["marginal_tail3"] == 0
    assert errors["joint_tail"] == pytest.approx(0.01)


def test_generated_missingness_and_degeneracy_cannot_select_their_own_support():
    items = []
    for group in range(2):
        real, alternative, pressure = _fixture(group)
        h = real.copy()
        if group == 0:
            h[:, 0] = 1
        items.append(_diagnose(group, real, alternative, h, pressure))
    result = _summarize(items)
    assert result["gate"]["decision"] == "inconclusive"
    assert result["gate"]["candidate_failures"]
    real, _, pressure = _fixture()
    h = real.copy()
    h[1, 0] = np.nan
    missing = _diagnose("missing", real, real, h, pressure)
    assert (
        missing["coverage"]
        .query('metric == "residual_scale"')
        .valid_pairs.eq(100)
        .all()
    )
    assert not missing["checks"].passed.all()
    assert _summarize([missing])["gate"]["decision"] == "stop"


def test_bootstrap_keeps_real_unsupported_groups_and_does_not_drop_undefined_draws():
    items = []
    for group in range(4):
        real, alternative, pressure = _fixture(group)
        if group:
            real[:] = np.nan
        items.append(_diagnose(group, real, alternative, real, pressure))
    result = _summarize(items, draws=99)
    intervals = result["intervals"]
    assert intervals.planned_groups.eq(4).all()
    assert intervals.paired_groups.eq(1).all()
    assert intervals.real_supported_groups.eq(1).all()
    assert intervals.finite_draws.between(1, 98).all()
    assert intervals[["lower", "upper"]].isna().all().all()
    assert result["gate"]["decision"] == "inconclusive"


def test_constant_real_statistics_are_undefined_and_never_zero_error():
    real = np.ones((100, 10))
    pressure = pd.Series(np.arange(100) == 0)
    item = _diagnose("constant", real, real, real, pressure)
    undefined = item["metrics"].loc[
        item["metrics"].metric.str.contains("acf|corr|scale")
    ]
    assert undefined.error.isna().all()
    assert undefined.reason.eq("undefined_real_statistic").all()
