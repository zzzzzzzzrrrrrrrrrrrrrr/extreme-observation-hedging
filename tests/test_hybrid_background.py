"""Synthetic oracles for the experimental joint residual background.

Expected units, timing, common support and tail masks were specified before
implementation review. No provider records or saved research outputs are used.
"""

from dataclasses import replace
from pathlib import Path
import pickle
import runpy
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hedging.simulation.methods.fixed_market import (
    FixedDesignBackground,
    FrozenStockLaw,
    JumpLaw,
    ScoreVol,
    market_state,
)
from hedging.simulation.methods.hybrid import joint_fhs


@pytest.fixture(scope="module")
def helper():
    directory = Path(__file__).parents[1] / "notebooks"
    with pytest.MonkeyPatch.context() as monkeypatch:
        for name in ("fullstack_experiment", "hybrid_diagnostics"):
            module = ModuleType(name)
            module.__dict__.update(runpy.run_path(str(directory / f"{name}.py")))
            monkeypatch.setitem(__import__("sys").modules, name, module)
        notebook = runpy.run_path(str(directory / "hybrid_experiment.py"))
    methods = vars(joint_fhs).copy()
    methods["draw_independent_background"] = notebook["draw_independent_background"]
    return SimpleNamespace(**methods)


@pytest.fixture
def law():
    return FrozenStockLaw(
        "synthetic-frozen-law",
        ScoreVol(np.log(2), 0.8, 0.0, 0.0, 5.0),
        JumpLaw(
            -2.0,
            2.0,
            (0.0, 0.0, 0.5),
            (0.1, 0.0, 0.0, 0.5, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.1, 0.5, 0.0, 0.0),
            (0.2, 0.4, 0.0, 0.0),
            (5.0, 0.8),
        ),
        0.01,
        None,
        0.0,
        0.0,
    )


def training_frame(n=300):
    dates = pd.bdate_range("2006-01-03", periods=n)
    raw = np.arange(n, dtype=float) - (n - 1) / 2
    residuals = pd.DataFrame({sid: raw.copy() for sid in range(1, 11)}, index=dates)
    market = pd.Series(0.01 * np.cos(np.arange(n) / 5), index=dates)
    return residuals, market


def manual_library(helper, law):
    library = {
        "focus_id": 1,
        "members": (1, 2, 3),
        "source_sessions": pd.to_datetime(["2008-01-02", "2008-01-03"]),
        "innovations": np.array([[2.0, -2.0, 3.0], [-2.0, 2.0, -3.0]]),
        "training_scales": np.array([0.01, 0.02, 0.03]),
        "centering": np.zeros(3),
    }
    # Seal only fixture provenance; numerical expectations do not use this helper.
    library["library_id"] = helper._library_id(library, law)
    return library


def design_market(n=12):
    return pd.Series(
        0.008 * np.cos(np.arange(n)),
        index=pd.bdate_range("2010-01-04", periods=n),
    )


def test_units_no_second_variance_normalization_and_column_order(helper, law):
    residuals, market = training_frame()
    libraries, audit = helper.make_libraries(residuals, market, law, [10])
    library = libraries[10]
    assert library["members"] == (10, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    expected_scale = residuals[10].std(ddof=1)
    np.testing.assert_allclose(library["training_scales"], expected_scale)
    np.testing.assert_allclose(library["innovations"].std(axis=0, ddof=1), 0.5)
    np.testing.assert_allclose(library["innovations"].mean(axis=0), 0, atol=1e-15)
    assert audit.status.tolist() == ["available"]
    reordered, _ = helper.make_libraries(residuals.iloc[:, ::-1], market, law, [10])
    assert reordered[10]["library_id"] == library["library_id"]
    scaled = residuals.copy()
    scaled[3] *= 8
    multiplied, _ = helper.make_libraries(scaled, market, law, [10])
    assert multiplied[10]["members"] == library["members"]
    np.testing.assert_allclose(multiplied[10]["innovations"], library["innovations"])
    position = library["members"].index(3)
    assert multiplied[10]["training_scales"][position] == pytest.approx(
        8 * expected_scale
    )


def test_center_only_final_common_dates_without_dropping_tail_rows(helper, law):
    residuals, market = training_frame()
    residuals.loc[residuals.index[:40], 2] = np.nan
    residuals.loc[residuals.index[:20], 3] = np.nan
    residuals.loc[residuals.index[-1], 1] += 1000
    libraries, _ = helper.make_libraries(residuals, market, law, [1])
    library = libraries[1]
    assert library["source_sessions"].equals(residuals.index[40:])
    members = list(library["members"])
    uncentered = residuals[members].div(residuals[members].std(ddof=1)) / 2
    common = uncentered.iloc[40:]
    np.testing.assert_allclose(library["centering"], common.mean())
    np.testing.assert_allclose(library["innovations"], common - common.mean())
    assert abs(library["centering"][0]) > 0.01
    assert np.abs(library["innovations"][-1, 0]) > law.jumps.cutoff


def test_greedy_support_and_ineligible_focus_are_explicit(helper, law):
    residuals, market = training_frame(320)
    residuals = residuals[[1, 2, 3, 4, 5]]
    residuals.loc[residuals.index[:80], 2] = np.nan
    residuals.loc[residuals.index[:121], 5] = np.nan
    libraries, audit = helper.make_libraries(
        residuals, market, law, [1, 5], group_size=3
    )
    assert libraries[1]["members"] == (1, 3, 4)
    assert audit.set_index("focus_id").loc[1, "skipped_support"] == 1
    assert audit.set_index("focus_id").loc[5, "status"] == "ineligible_focus"
    incomplete, evidence = helper.make_libraries(
        residuals[[1, 2, 3]], market, law, [1], group_size=3
    )
    assert not incomplete
    assert evidence.status.tolist() == ["insufficient_common_group"]
    assert evidence.members.iloc[0] == (1, 3)


def test_signed_correlations_do_not_prioritize_negative_neighbors(helper, law):
    residuals, market = training_frame()
    t = np.arange(len(residuals))
    residuals[2] *= -1
    residuals[3] += 40 * np.sin(t)
    libraries, _ = helper.make_libraries(
        residuals[[1, 2, 3]], market, law, [1], group_size=2
    )
    assert libraries[1]["members"] == (1, 3)


def test_pairwise_support_does_not_substitute_for_group_intersection(helper, law):
    residuals, market = training_frame()
    residuals = residuals[[1, 2, 3, 4]]
    residuals.loc[residuals.index[:40], 2] = np.nan
    residuals.loc[residuals.index[-40:], 3] = np.nan
    # Each neighbor overlaps the focus for 260 dates, but their joint overlap is 220.
    libraries, audit = helper.make_libraries(residuals, market, law, [1], group_size=3)
    assert libraries[1]["members"] == (1, 2, 4)
    assert len(libraries[1]["source_sessions"]) == 260
    assert audit.skipped_support.iloc[0] == 1
    incomplete, audit = helper.make_libraries(
        residuals[[1, 2, 3]], market, law, [1], group_size=3
    )
    assert not incomplete
    assert audit.status.tolist() == ["insufficient_common_group"]


def test_missing_days_advance_filter_and_source_tail_mask_precedes_centering(
    helper, law
):
    residuals, market = training_frame()
    residuals = residuals[[1, 2]] / 1000 + 0.4
    residuals.loc[residuals.index[100:105], 1] = np.nan
    law = replace(law, volatility=ScoreVol(0.1, 0.8, 0.09, 0.4, 5.0))
    libraries, _ = helper.make_libraries(residuals, market, law, [1], group_size=2)
    library = libraries[1]
    y = residuals.div(residuals.std(ddof=1)).to_numpy()
    # Independent scalar recurrence: missing and pre-centering tail scores are 0.
    x = market.to_numpy()
    state = np.full(2, 0.1)
    states, filtered = [], []
    for t, row in enumerate(y):
        states.append(state.copy())
        q = row / np.exp(state)
        filtered.append(q)
        score = np.zeros(2)
        for j in range(2):
            if np.isfinite(q[j]) and abs(q[j]) <= 2:
                score[j] = 6 * q[j] ** 2 / (3 + q[j] ** 2) - 1
        past = np.r_[np.full(max(0, 20 - t), 0.01), x[max(0, t - 20) : t]]
        spill = np.clip(np.log(np.sqrt(np.mean(past**2)) / 0.01), -3, 3)
        state = 0.1 + 0.8 * (state - 0.1) + 0.09 * score + 0.4 * spill
    filtered, states = np.array(filtered), np.array(states)
    common = np.isfinite(filtered).all(axis=1)
    expected = filtered[common]
    np.testing.assert_allclose(
        library["innovations"], expected - expected.mean(axis=0), atol=1e-12
    )
    assert states[104, 0] != pytest.approx(states[100, 0])
    np.testing.assert_allclose(library["centering"], expected.mean(axis=0))


def test_joint_row_sampling_pre_update_scale_and_strict_tail_boundary(helper, law):
    law = replace(law, volatility=ScoreVol(0.2, 0.7, 0.1, 0.3, 5.0))
    library, market = manual_library(helper, law), design_market()
    result = helper.draw_joint_background(
        library, market, law, seed=2026120820, preceding_market=np.full(20, 0.03)
    )
    indices = np.random.default_rng(2026120820).integers(2, size=len(market))
    np.testing.assert_array_equal(result["source_indices"], indices)
    np.testing.assert_array_equal(
        result["innovations"], library["innovations"][indices]
    )
    np.testing.assert_allclose(result["pre_log_scales"][0], 0.2)
    np.testing.assert_array_equal(result["tail_flags"][0], [False, False, True])
    score_at_boundary = 6 * 4 / (3 + 4) - 1
    np.testing.assert_allclose(
        result["pre_log_scales"][1],
        0.2
        + 0.1 * np.array([score_at_boundary, score_at_boundary, 0])
        + 0.3 * np.log(3),
    )
    np.testing.assert_allclose(
        result["epsilon"],
        library["training_scales"]
        * np.exp(result["pre_log_scales"])
        * result["innovations"],
    )
    # Exact empirical-bank mean zero does not impose zero sample-path mean.
    np.testing.assert_array_equal(library["innovations"].mean(axis=0), 0)
    assert not np.allclose(result["innovations"].mean(axis=0), 0)


def test_future_market_and_longer_draw_cannot_change_an_earlier_background(helper, law):
    law = replace(law, volatility=ScoreVol(0.1, 0.8, 0.1, 0.5, 5))
    library, market = manual_library(helper, law), design_market()
    baseline = helper.draw_joint_background(library, market, law, seed=33)
    short = helper.draw_joint_background(library, market.iloc[:5], law, seed=33)
    np.testing.assert_array_equal(short["epsilon"], baseline["epsilon"][:5])
    changed = market.copy()
    changed.iloc[0] = 0.2
    altered = helper.draw_joint_background(library, changed, law, seed=33)
    np.testing.assert_array_equal(altered["epsilon"][:2], baseline["epsilon"][:2])
    assert not np.allclose(altered["pre_log_scales"][2], baseline["pre_log_scales"][2])
    future = market.copy()
    future.iloc[7:] = 0.5
    future_result = helper.draw_joint_background(library, future, law, seed=33)
    np.testing.assert_array_equal(future_result["epsilon"][:8], baseline["epsilon"][:8])


def test_anchor_scale_applied_once_and_pickle_reproducibility(helper, law):
    residuals, training = training_frame()
    libraries, _ = helper.make_libraries(residuals, training, law, [1])
    library, market = libraries[1], design_market()
    first = helper.draw_joint_background(library, market, law, seed=5)
    scaled = library["training_scales"].copy()
    scaled[0] *= 4
    second = helper.draw_joint_background(
        library,
        market,
        law,
        seed=5,
        anchor_scales=dict(zip(library["members"], scaled)),
    )
    np.testing.assert_array_equal(first["innovations"], second["innovations"])
    np.testing.assert_array_equal(first["pre_log_scales"], second["pre_log_scales"])
    np.testing.assert_allclose(second["epsilon"][:, 0], 4 * first["epsilon"][:, 0])
    np.testing.assert_array_equal(second["epsilon"][:, 1:], first["epsilon"][:, 1:])
    restored = pickle.loads(pickle.dumps((library, first)))
    repeated = helper.draw_joint_background(restored[0], market, law, seed=5)
    np.testing.assert_array_equal(repeated["epsilon"], restored[1]["epsilon"])


def test_independent_fixed_columns_and_exact_focal_reuse(helper, law):
    law = replace(law, volatility=ScoreVol(0.1, 0.8, 0.1, 0.03, 5.0))
    library, market = manual_library(helper, law), design_market(25)
    baseline = helper.draw_independent_background(library, market, law, seed=92)
    spill, z, variance = market_state(market.to_numpy(), law.market_sd)
    design = FixedDesignBackground(
        market.to_numpy(), spill, z, variance, law.volatility, law.jumps
    )
    for j, stream in enumerate(np.random.SeedSequence(92).spawn(3)):
        path, flags = design.draw_with_flags(np.random.default_rng(stream))
        np.testing.assert_array_equal(
            baseline["epsilon"][:, j],
            library["training_scales"][j] * path.stock_innovations,
        )
        np.testing.assert_array_equal(baseline["tail_flags"][:, j], flags)
    focal = {
        "epsilon": np.linspace(-0.1, 0.1, len(market)),
        "tail_flags": np.arange(len(market)) % 2 == 0,
    }
    overridden = helper.draw_independent_background(
        library, market, law, seed=92, focal_background=focal
    )
    assert overridden["epsilon"][:, 0].tobytes() == focal["epsilon"].tobytes()
    assert overridden["tail_flags"][:, 0].tobytes() == focal["tail_flags"].tobytes()
    np.testing.assert_array_equal(
        overridden["epsilon"][:, 1:], baseline["epsilon"][:, 1:]
    )
    np.testing.assert_array_equal(
        overridden["tail_flags"][:, 1:], baseline["tail_flags"][:, 1:]
    )
    assert overridden["source_indices"] is None and overridden["focal_reused"]


def test_out_of_training_dates_rejected_before_filtering(helper, law, monkeypatch):
    residuals, market = training_frame()
    residuals.index = pd.bdate_range("2010-01-04", periods=len(residuals))
    market.index = residuals.index
    monkeypatch.setattr(
        ScoreVol, "filtered", lambda *a, **kw: pytest.fail("Must not filter")
    )
    with pytest.raises(ValueError, match="2006--2009"):
        helper.make_libraries(residuals, market, law, [1])


def test_misaligned_input_or_ambiguous_scale_and_flags_are_rejected(helper, law):
    residuals, market = training_frame()
    with pytest.raises(ValueError, match="same dates"):
        helper.make_libraries(residuals, market.iloc[:-1], law, [1])
    library, market = manual_library(helper, law), design_market()
    with pytest.raises(ValueError, match="every group member"):
        helper.draw_joint_background(
            library, market, law, seed=1, anchor_scales={1: 0.1}
        )
    with pytest.raises(ValueError, match="original boolean flags"):
        helper.draw_independent_background(
            library,
            market,
            law,
            seed=1,
            focal_background={
                "epsilon": np.ones(len(market)),
                "tail_flags": np.ones(len(market)),
            },
        )


def test_library_identity_rejects_mutated_innovations_or_another_filter(helper, law):
    library, market = manual_library(helper, law), design_market()
    other = replace(law, volatility=replace(law.volatility, feedback=0.01))
    with pytest.raises(ValueError, match="differs from its identity"):
        helper.draw_joint_background(library, market, other, seed=1)
    library["innovations"][0, 0] += 0.1
    with pytest.raises(ValueError, match="differs from its identity"):
        helper.draw_independent_background(library, market, law, seed=1)
