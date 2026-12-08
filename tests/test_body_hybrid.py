"""Synthetic body-substitution oracles agreed before implementation review."""

from dataclasses import replace
import pickle
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from hedging.simulation.methods.hybrid import empirical_body

import numpy as np
import pandas as pd
import pytest
from scipy.special import stdtr, stdtrit

from hedging.simulation import FamilyRequest
from hedging.simulation.methods.fixed_market import (
    FixedMarketFamily,
    FrozenStockLaw,
    JumpLaw,
    OnsetCollision,
    ScoreVol,
)


class SyntheticMarks:
    def __init__(self, multiplier=1.0):
        self.multiplier = multiplier

    def draw(self, kind, count, rng):
        amplitude, half = {"B": (-0.6, 4.0), "O": (5.0, 0.5), "V": (3.0, 2.0)}[kind]
        return np.array([amplitude * self.multiplier]), np.array([half]), np.array([1])


@pytest.fixture
def helper(monkeypatch):
    directory = Path(__file__).parents[1] / "notebooks"
    module = ModuleType("fullstack_experiment")
    module.__dict__.update(runpy.run_path(str(directory / "fullstack_experiment.py")))
    monkeypatch.setitem(sys.modules, "fullstack_experiment", module)
    orchestration = runpy.run_path(str(directory / "body_experiment.py"))
    return SimpleNamespace(
        **vars(empirical_body),
        paired_body_families=orchestration["paired_body_families"],
    )


@pytest.fixture
def law():
    return FrozenStockLaw(
        "synthetic",
        ScoreVol(0.1, 0.8, 0.08, 0.03, 5.0),
        JumpLaw(
            -2.0,
            2.0,
            (0.0, 0.1, 0.5),
            (0.1, 0.2, 0.1, 0.6, 0.05, 0.1),
            (0.4, -0.2, 0.1),
            (0.1, 0.4, 0.1, 0.05),
            (0.2, 0.3, -0.05, -0.03),
            (5.0, 0.8),
        ),
        0.01,
        SyntheticMarks(),
        0.0,
        0.0,
    )


def training():
    dates = pd.bdate_range("2006-01-03", periods=300)
    t = np.arange(len(dates))
    residuals = pd.DataFrame(
        {101: 0.01 * np.sin(t) + 0.004, 102: 0.02 * np.cos(t / 3) + 0.001}, index=dates
    )
    market = pd.Series(0.01 * np.cos(t / 5), index=dates)
    return residuals, market


def inputs():
    market = pd.Series(
        0.01 * np.sin(np.arange(80)), index=pd.bdate_range("2010-01-04", periods=80)
    )
    request = FamilyRequest("synthetic-body-test", 0, dict(N=1, B=2, O=3, V=4))
    settings = dict(
        base_beta=0.8,
        residual_scale=0.01,
        onset=50,
        previous_session=pd.Timestamp("2009-12-31"),
    )
    return market, request, settings


def manual_library(helper, law, values):
    values = np.sort(np.asarray(values, dtype=float))
    library = {
        "values": values,
        "mean": float(values.mean()),
        "variance": float(values.var()),
        "cutoff": law.jumps.cutoff,
        "training_scales": {101: 0.01},
        "coverage": {},
        "source_id": "synthetic-body-bank",
        "frozen_fit_id": law.fit_id,
        "filter_spec": helper._filter_spec(law),
    }
    library["library_id"] = helper._library_identity(library)
    return library


def constant_clock_law(law):
    jumps = replace(
        law.jumps,
        stock_clock=(-np.log(0.8), 0.0, 0.0, 0.6, 0.0, 0.0),
        mark_sign=(np.log(3), 0.0, 0.0),
        positive_tail=(0.0, 2.0, 0.0, 0.0),
        negative_tail=(0.0, 2.0, 0.0, 0.0),
    )
    return replace(law, jumps=jumps)


def fixed_uniforms(monkeypatch, n, *, size, jump_onset=False):
    values = np.zeros((n, 3))
    values[:, 0] = np.where(np.arange(n) % 2 == 0, 0.1, 0.9)
    values[50, 0] = 0.1 if jump_onset else 0.9
    values[:, 1] = 0.1
    values[:, 2] = size

    class FixedUniformRng:
        def random(self, shape):
            assert shape == values.shape
            return values.copy()

    monkeypatch.setattr(np.random, "default_rng", lambda seed: FixedUniformRng())
    return values


def test_source_units_support_boundary_and_stock_day_weights(helper, law, monkeypatch):
    residuals, market = training()
    residuals.loc[residuals.index[200:], 101] = np.nan
    residuals[103] = residuals[102]
    residuals.loc[residuals.index[199:], 103] = np.nan
    residuals[104] = 0.0
    expected = residuals[[101, 102]].div(residuals[[101, 102]].std(ddof=1)).to_numpy()
    q = np.column_stack(
        [np.r_[np.full(200, 0.2), np.full(100, np.nan)], np.full(300, 1.2)]
    )
    q[0, 1], q[1, 1] = 2.0, 2.1

    def filtered(self, y, spill, missing=None, cutoff=None):
        np.testing.assert_allclose(y, expected, equal_nan=True)
        assert y.shape == (300, 2) and np.isnan(y[200:, 0]).all()
        assert cutoff == 2.0
        return q.copy()

    monkeypatch.setattr(ScoreVol, "filtered", filtered)
    library = helper.make_body_library(residuals, market, law)
    expected_values = np.sort(np.r_[np.full(200, 0.2), 2.0, np.full(298, 1.2)])
    np.testing.assert_array_equal(library["values"], expected_values)
    assert library["mean"] == expected_values.mean()
    assert library["variance"] == expected_values.var(ddof=0)
    assert library["coverage"]["body_rows_by_stock"] == {101: 200, 102: 299}
    assert library["coverage"]["eligible_stocks"] == 2
    assert library["coverage"]["tail_rows"] == 1
    assert library["mean"] != pytest.approx(
        (0.2 + np.r_[2.0, np.full(298, 1.2)].mean()) / 2
    )


def test_real_filter_library_retains_nonzero_mean_and_is_column_order_invariant(
    helper, law
):
    residuals, market = training()
    library = helper.make_body_library(residuals, market, law)
    assert abs(library["mean"]) > 0.1
    assert library["variance"] != pytest.approx(1)
    reordered = helper.make_body_library(residuals.iloc[:, ::-1], market, law)
    assert reordered["library_id"] == library["library_id"]
    restored = pickle.loads(pickle.dumps(library))
    np.testing.assert_array_equal(restored["values"], library["values"])


def test_exact_A_and_actual_interventions_including_suppressed_O_reversal(helper, law):
    residuals, training_market = training()
    library = helper.make_body_library(residuals, training_market, law)
    market, request, settings = inputs()
    result = helper.paired_body_families(law, library, market, request, **settings)
    baseline = FixedMarketFamily(law, market, **settings)(
        family_id=request.family_id, seed=request.seed, path_ids=dict(request.path_ids)
    )
    assert result["A"].content_id == baseline.content_id
    assert result["A"].generation_id == baseline.generation_id
    pd.testing.assert_frame_equal(result["A"].truth, baseline.truth)
    pd.testing.assert_frame_equal(
        result["A"].history.at_session_closes(), baseline.history.at_session_closes()
    )
    a, h = result["A"], result["H"]
    assert a.family_id == h.family_id and a.innovation_group_id == h.innovation_group_id
    assert set(a.history.series_ids).isdisjoint(h.history.series_ids)
    assert a.generation_id != h.generation_id and a.dgp_id != h.dgp_id
    keys = ["mechanism", "session"]
    for column in helper.COPIED_FIELDS:
        np.testing.assert_array_equal(
            a.truth.set_index(keys)[column].sort_index(),
            h.truth.set_index(keys)[column].sort_index(),
        )
    assert result["latent"]["tail_flags"][51]
    o = h.truth.loc[h.truth.mechanism.eq("O")].set_index("session")
    assert o.loc[market.index[50], "additive_shock"] != 0
    assert o.loc[market.index[51], "additive_shock"] == 0
    assert (
        result["audit"]["A_observations_exact"]
        and result["audit"]["A_background_exact"]
    )
    h.verify()


def test_full_mixture_centering_on_both_branches_and_shared_raw_GPD(
    helper, law, monkeypatch
):
    law = constant_clock_law(law)
    library = manual_library(helper, law, [-0.5, 1.5])
    market, request, settings = inputs()
    fixed_uniforms(monkeypatch, len(market), size=1 - np.exp(-1.5))
    result = helper.paired_body_families(law, library, market, request, **settings)
    latent = result["latent"]
    np.testing.assert_allclose(latent["jump_probability"], 0.2)
    np.testing.assert_allclose(latent["tail_mean"], 2.0)
    np.testing.assert_allclose(latent["conditional_mean_H"], 0.8)
    np.testing.assert_allclose(latent["tail_raw"], 5.0)
    np.testing.assert_array_equal(
        latent["raw_H"][latent["tail_flags"]], latent["raw_A"][latent["tail_flags"]]
    )
    np.testing.assert_allclose(latent["innovation_H"][latent["tail_flags"]], 4.2)
    np.testing.assert_allclose(latent["innovation_H"][~latent["tail_flags"]], 0.7)
    assert (1 - 0.2) * 0.5 + 0.2 * 2.0 - 0.8 == pytest.approx(0)
    assert not np.allclose(
        latent["epsilon_H"][latent["tail_flags"]],
        latent["epsilon_A"][latent["tail_flags"]],
    )


def test_original_flags_control_H_scores_after_centering_crosses_cutoff(
    helper, law, monkeypatch
):
    law = constant_clock_law(law)
    library = manual_library(helper, law, [-2.0, 2.0, 2.0])
    market, request, settings = inputs()
    fixed_uniforms(monkeypatch, len(market), size=0.01)
    latent = helper.paired_body_families(law, library, market, request, **settings)[
        "latent"
    ]
    assert latent["tail_flags"][0] and abs(latent["innovation_H"][0]) < 2
    assert not latent["tail_flags"][1] and abs(latent["innovation_H"][1]) > 2
    q = latent["innovation_H"]
    for t in (0, 1):
        state = latent["pre_log_scale_H"][t]
        score = 0 if t == 0 else 6 * q[t] ** 2 / (3 + q[t] ** 2) - 1
        expected = 0.1 + 0.8 * (state - 0.1) + 0.08 * score + 0.03 * latent["spill"][t]
        assert latent["pre_log_scale_H"][t + 1] == pytest.approx(expected)
        assert latent["epsilon_H"][t] == pytest.approx(0.01 * np.exp(state) * q[t])


def test_identity_body_substitution_recovers_A_to_roundoff(helper, law, monkeypatch):
    law = constant_clock_law(law)
    market, request, settings = inputs()
    sizes = np.resize(np.array([0.25, 0.75]), len(market))
    fixed_uniforms(monkeypatch, len(market), size=sizes)
    df, scale = law.jumps.body
    bound = stdtr(df, law.jumps.cutoff / scale)
    body_values = scale * stdtrit(
        df, 1 - bound + np.array([0.25, 0.75]) * (2 * bound - 1)
    )
    library = manual_library(helper, law, body_values)
    assert abs(library["mean"]) < 1e-15
    result = helper.paired_body_families(law, library, market, request, **settings)
    latent = result["latent"]
    np.testing.assert_array_equal(latent["body_H"], latent["body_A"])
    assert latent["tail_flags"].any()
    for field in ("innovation", "pre_log_scale", "epsilon"):
        np.testing.assert_allclose(
            latent[f"{field}_H"], latent[f"{field}_A"], rtol=2e-14, atol=2e-14
        )
    for mechanism in request.path_ids:
        a_sid = (
            result["A"].path_manifest.set_index("mechanism").loc[mechanism, "series_id"]
        )
        h_sid = (
            result["H"].path_manifest.set_index("mechanism").loc[mechanism, "series_id"]
        )
        a = result["A"].history.at_session_closes()
        h = result["H"].history.at_session_closes()
        np.testing.assert_allclose(
            a.loc[a.series_id.eq(a_sid), "stock_excess"],
            h.loc[h.series_id.eq(h_sid), "stock_excess"],
            rtol=2e-14,
            atol=2e-14,
        )


def test_interventions_do_not_feed_background_and_changed_bank_does_not_change_A(
    helper, law
):
    residuals, training_market = training()
    library = helper.make_body_library(residuals, training_market, law)
    market, request, settings = inputs()
    first = helper.paired_body_families(law, library, market, request, **settings)
    other_bank = manual_library(helper, law, [-0.5, 0.8, 1.2])
    second = helper.paired_body_families(law, other_bank, market, request, **settings)
    assert first["A"].content_id == second["A"].content_id
    pd.testing.assert_frame_equal(first["A"].truth, second["A"].truth)
    assert first["H"].generation_id != second["H"].generation_id
    altered_marks = helper.paired_body_families(
        replace(law, marks=SyntheticMarks(1.1)), library, market, request, **settings
    )
    np.testing.assert_array_equal(
        first["latent"]["epsilon_H"], altered_marks["latent"]["epsilon_H"]
    )
    assert first["H"].generation_id != altered_marks["H"].generation_id


def test_same_source_repeats_and_subset_preserves_shared_draws(helper, law):
    residuals, training_market = training()
    library = helper.make_body_library(residuals, training_market, law)
    market, request, settings = inputs()
    full = helper.paired_body_families(law, library, market, request, **settings)
    repeated = helper.paired_body_families(
        law, pickle.loads(pickle.dumps(library)), market, request, **settings
    )
    assert full["H"].content_id == repeated["H"].content_id
    only_b = FamilyRequest(
        request.family_id, request.seed, {"B": request.path_ids["B"]}
    )
    subset = helper.paired_body_families(law, library, market, only_b, **settings)
    np.testing.assert_array_equal(
        full["latent"]["epsilon_H"], subset["latent"]["epsilon_H"]
    )
    sid = subset["H"].history.series_ids[0]
    observed = full["H"].history.at_session_closes()
    expected = observed.loc[observed.series_id.eq(sid)].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, subset["H"].history.at_session_closes())


def test_native_hybrid_never_generates_fixed_control(law, monkeypatch):
    residuals, training_market = training()
    library = empirical_body.make_body_library(residuals, training_market, law)
    market, request, settings = inputs()
    generator = empirical_body.EmpiricalBodyFamily(law, library, market, **settings)

    def forbidden_control(*args, **kwargs):
        pytest.fail("A standalone hybrid must not generate a fixed control")

    monkeypatch.setattr(FixedMarketFamily, "__call__", forbidden_control)
    kwargs = dict(
        family_id=request.family_id, path_ids=request.path_ids, seed=request.seed
    )
    output = generator(**kwargs)
    output.verify()
    assert "native-treatments" in output.dgp_version
    assert output.content_id == generator(**kwargs).content_id
    observed = output.history.at_session_closes().merge(
        output.path_manifest[["series_id", "mechanism"]], on="series_id"
    )
    wide = observed.pivot(index="session", columns="mechanism", values="stock_excess")
    for state in ("B", "O", "V"):
        np.testing.assert_array_equal(
            wide[state].iloc[: settings["onset"]], wide.N.iloc[: settings["onset"]]
        )
    only_b = generator(**{**kwargs, "path_ids": {"B": request.path_ids["B"]}})
    sid = only_b.history.series_ids[0]
    pd.testing.assert_frame_equal(
        output.history.at_session_closes()
        .loc[lambda frame: frame.series_id.eq(sid)]
        .reset_index(drop=True),
        only_b.history.at_session_closes(),
    )


def test_hybrid_rejects_nonfinite_conditional_tail_mean(law):
    residuals, market = training()
    library = empirical_body.make_body_library(residuals, market, law)
    invalid = replace(
        law, jumps=replace(law.jumps, positive_tail=(1.0, 0.4, 0.1, 0.05))
    )
    with pytest.raises(ValueError, match="finite GPD tail means"):
        empirical_body.draw_body_background(
            invalid, library, market, seed=1, residual_scale=0.01
        )


def test_paired_background_rejects_different_market_even_at_zero_beta(law):
    law = replace(
        law, jumps=replace(law.jumps, stock_clock=(0.0, 0.0, 0.0, 0.5, 0.0, 0.0))
    )
    residuals, training_market = training()
    library = empirical_body.make_body_library(residuals, training_market, law)
    market, request, settings = inputs()
    request = FamilyRequest(request.family_id, request.seed, {"N": 1})
    settings["base_beta"] = 0.0
    original = FixedMarketFamily(law, market, **settings)(
        family_id=request.family_id, seed=request.seed, path_ids=request.path_ids
    )
    with pytest.raises(ValueError, match="market returns differ"):
        empirical_body.apply_body_background(
            original,
            law,
            library,
            -market,
            request,
            residual_scale=settings["residual_scale"],
        )


def test_A_collision_rejects_pair_without_replacement(helper, law, monkeypatch):
    law = constant_clock_law(law)
    library = manual_library(helper, law, [-0.5, 1.5])
    market, request, settings = inputs()
    fixed_uniforms(monkeypatch, len(market), size=0.2, jump_onset=True)
    with pytest.raises(OnsetCollision):
        helper.paired_body_families(law, library, market, request, **settings)


def test_sealed_or_misaligned_training_and_mutated_library_rejected(
    helper, law, monkeypatch
):
    residuals, market = training()
    with pytest.raises(ValueError, match="match exactly"):
        helper.make_body_library(residuals, market.iloc[:-1], law)
    residuals.index = pd.bdate_range("2010-01-04", periods=len(residuals))
    market.index = residuals.index
    monkeypatch.setattr(
        ScoreVol,
        "filtered",
        lambda *a, **kw: pytest.fail("Cannot filter future inputs"),
    )
    with pytest.raises(ValueError, match="2006--2009"):
        helper.make_body_library(residuals, market, law)
    library = manual_library(helper, law, [-0.5, 1.5])
    library["values"][0] += 0.01
    market, request, settings = inputs()
    with pytest.raises(ValueError, match="differs from its identity"):
        helper.paired_body_families(law, library, market, request, **settings)
