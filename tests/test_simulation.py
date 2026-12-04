"""Counterexamples for paired mechanism generation and observable/truth isolation."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.gaussian import SimulationSettings, simulate_family
from hedging.simulation.mechanisms import beta_jumps, normal


IDS = {"N": 73, "O": 29, "V": 41, "B": 12}


@pytest.fixture
def calibration():
    records = pd.DataFrame(
        {
            "series_id": [303, 304, 305],
            "session": pd.to_datetime(["2010-01-29", "2010-02-26", "2010-03-31"]),
            "beta_after": [1.25, -0.8, 0.9],
            "residual_sd": [0.003, 0.025, 0.008],
            "residual_mad": [0.001, 0.012, 0.006],
            "sd_usable": [True, False, False],
            "mad_usable": [False, True, False],
        }
    )
    return SimpleNamespace(
        market_sd=0.01,
        records=records,
        source_id="fixture-v1",
        artifact_id="fixture-cal-v1",
    )


@pytest.fixture
def settings():
    return SimulationSettings(
        warmup_sessions=4,
        sample_sessions=32,
        residual_scale="residual_sd",
        outlier_probability=0.3,
        outlier_duration=2,
        outlier_scale=3.0,
        volatility_probability=0.3,
        volatility_duration=3,
        volatility_multiplier=2.5,
        beta_jump_probability=0.4,
        beta_jump_sd=0.3,
        beta_half_life=1,
        risk_free_return=0,
    )


def test_paths_share_primitive_noise_and_follow_distinct_mechanism_equations(
    calibration, settings
):
    family = simulate_family(
        calibration, settings, family_id="unit", path_ids=IDS, seed=23
    )
    # Published pre-refactor digest binds the sampled anchor, draws and all paths.
    assert family.generation_id == (
        "4e1c20411ab7219464c090ce65e72c11c40cad70f92c3a0296dad9aa5c807ca3"
    )
    observations = family.history.at_session_closes().set_index(
        ["series_id", "session"]
    )
    truth = family.truth.set_index(["series_id", "session"])
    public_ids = family.path_manifest.set_index("mechanism")["series_id"]
    normal = observations.loc[public_ids["N"]]
    x = normal["market_excess"].to_numpy()
    residual = normal["stock_excess"].to_numpy() - 1.25 * x
    assert family.first_signal_session == 5
    assert (family.source_series_id, family.source_session) == (
        303,
        pd.Timestamp("2010-01-29"),
    )
    assert (family.base_beta, family.base_residual_scale) == (1.25, 0.003)
    for state, sid in public_ids.items():
        observed = observations.loc[sid]
        labels = truth.loc[sid]
        np.testing.assert_array_equal(observed["market_excess"], x)
        assert (
            labels["mechanism"].eq(state).all() and labels["family_id"].eq("unit").all()
        )
        assert labels.index.tolist() == list(range(1, 37))
        starts = labels["shock_start"].to_numpy()
        if state == "N":
            assert not starts.any()
        else:
            assert starts.any() and (~starts).any()  # A quiet day keeps the path label.
        if state == "B":
            jumps = labels["beta_jump"].to_numpy()
            assert (jumps[~starts] == 0).all()
            # A half-life of one session gives jump weights 1, 1/2, 1/4, ...
            expected_beta = (
                1.25 + np.convolve(jumps, 0.5 ** np.arange(len(x)))[: len(x)]
            )
        else:
            expected_beta = np.full(len(x), 1.25)
        np.testing.assert_allclose(labels["true_beta"], expected_beta)
        expected = expected_beta * x + residual
        if state == "V":
            expected_multiplier = [
                2.5 if starts[max(0, i - 2) : i + 1].any() else 1.0
                for i in range(len(x))
            ]
            np.testing.assert_array_equal(
                labels["residual_multiplier"], expected_multiplier
            )
            expected = expected_beta * x + residual * expected_multiplier
        elif state == "O":
            pulse = labels["additive_shock"].to_numpy()
            for i in np.flatnonzero(~starts):
                # A shock lasts exactly two sessions unless restarted.
                assert pulse[i] == (pulse[i - 1] if i and starts[i - 1] else 0.0)
            assert (pulse[starts] != 0).all()
            expected += pulse
        np.testing.assert_allclose(observed["stock_excess"], expected, atol=1e-14)
    assert (
        not set(family.truth.columns)
        .difference({"series_id", "session"})
        .intersection(observations.columns)
    )
    before = family.history.at_session_closes()
    family.truth.loc[:, "true_beta"] = 99
    assert_frame_equal(before, family.history.at_session_closes())
    with pytest.raises(ValueError, match="changed after delivery"):
        family.feature_artifact(lambda history: before, feature_spec_id="causal-v1")


def test_family_identity_and_variant_order_control_replay(calibration, settings):
    full = simulate_family(
        calibration, settings, family_id="siblings", path_ids=IDS, seed=19
    )
    part = simulate_family(
        calibration,
        replace(settings, sample_sessions=12),
        family_id="siblings",
        path_ids={"B": 12, "O": 29},
        seed=19,
    )
    keep = full.path_manifest.loc[
        full.path_manifest.mechanism.isin(["B", "O"]), "series_id"
    ]
    rows = full.history.at_session_closes()
    subset = rows.loc[rows.session.le(16) & rows.series_id.isin(keep)]
    assert_frame_equal(part.history.at_session_closes(), subset.reset_index(drop=True))
    subset_truth = full.truth.loc[
        full.truth.session.le(16) & full.truth.series_id.isin(keep)
    ]
    assert_frame_equal(part.truth, subset_truth.reset_index(drop=True))
    unrelated = simulate_family(
        calibration, settings, family_id="other-family", path_ids=IDS, seed=19
    )
    assert unrelated.history.market_id != full.history.market_id
    first = full.history.market_at_close(36)["market_excess"]
    second = unrelated.history.market_at_close(36)["market_excess"]
    assert not first.equals(second)


def test_class_assignment_cannot_change_equivalent_public_observations(
    calibration, settings
):
    # Every mechanism has exactly the same stock/market values in this fixture.
    # Deliberately supply revealing private tokens, then swap N's and B's tokens.
    quiet = replace(
        settings,
        outlier_probability=0,
        volatility_probability=0,
        beta_jump_probability=0,
    )
    tokens = {m: m for m in ("N", "O", "V", "B")}

    def family(mapping):
        return simulate_family(
            calibration, quiet, family_id="unit", seed=23, path_ids=mapping
        )

    a = family(tokens)
    b = family(tokens | {"N": "B", "B": "N"})
    replay = family(dict(reversed(tokens.items())))
    rows = a.history.at_session_closes()
    assert not set(a.history.series_ids).intersection(tokens)
    assert a.history.series_ids.equals(b.history.series_ids)
    assert a.history.market_id == b.history.market_id
    assert_frame_equal(rows, b.history.at_session_closes())
    assert_frame_equal(rows, replay.history.at_session_closes())
    assert not rows.attrs
    assert a.generation_id != b.generation_id
    assert replay.generation_id == a.generation_id
    assert set(a.path_manifest.series_id) == set(a.history.series_ids)
    assert set(a.path_manifest.first_session) == {1}
    assert set(a.path_manifest.first_signal_session) == {5}
    assert set(a.path_manifest.last_session) == {36}
    assert set(a.path_manifest.clock_id) == {b.history.calendar.clock_id}
    assert a.history.calendar.clock_id == replay.history.calendar.clock_id


def test_supervision_identity_travels_only_with_training_artifacts(
    calibration, settings
):
    args = dict(family_id="family", path_ids={"B": "B"}, seed=11)
    a = simulate_family(calibration, settings, **args)
    b = simulate_family(calibration, replace(settings, beta_jump_probability=1), **args)
    assert a.history.series_ids.equals(b.history.series_ids)
    assert a.history.market_id == b.history.market_id
    for family in (a, b):
        raw = family.history.at_session_closes()[["series_id", "session"]]

        def produce(history):
            assert history is family.history
            return raw

        artifact = family.feature_artifact(produce, feature_spec_id="test-v1")
        assert {
            key: artifact.attrs[key]
            for key in ("generation_id", "feature_spec_id", "dgp_id", "dgp_version")
        } == {
            "generation_id": family.generation_id,
            "feature_spec_id": "test-v1",
            "dgp_id": "gaussian",
            "dgp_version": "simulate_family/v1",
        }
        assert not raw.attrs
        assert artifact.columns.tolist() == ["series_id", "session"]
        assert family.truth.attrs["generation_id"] == family.generation_id
        assert family.path_manifest.generation_id.tolist() == [family.generation_id]
    assert a.generation_id != b.generation_id
    with pytest.raises(ValueError, match="different generation"):
        a.feature_artifact(lambda _: artifact, feature_spec_id="test-v1")


def test_base_sampling_respects_protocol_and_stock_then_month_weighting(
    calibration, settings
):
    robust = replace(
        settings, residual_scale="residual_mad", warmup_sessions=0, sample_sessions=1
    )
    single = simulate_family(
        calibration, robust, family_id="a", path_ids={"N": 100}, seed=2
    )
    assert (
        single.source_series_id,
        single.source_session,
        single.base_beta,
        single.base_residual_scale,
    ) == (
        304,
        pd.Timestamp("2010-02-26"),
        -0.8,
        0.012,
    )
    # Adding 11 months for stock 303 leaves its chance of selection unchanged.
    records = calibration.records.iloc[:2].assign(mad_usable=True)
    larger = records.iloc[[0] * 11].copy().reset_index(drop=True)
    larger["session"] = pd.date_range("2010-02-26", periods=11, freq="BME")
    larger["beta_after"] = 0.1 * np.arange(11)
    larger["residual_mad"] = 0.01 + 0.001 * np.arange(11)
    expanded = pd.concat([larger, records], ignore_index=True)
    ids_seen = set()
    calibration.records = records
    richer = SimpleNamespace(
        source_id="more-months",
        artifact_id="more-months-cal",
        market_sd=0.01,
        records=expanded,
    )
    for seed in range(10):
        args = {"family_id": "a", "path_ids": {"N": 100}, "seed": seed}
        original = simulate_family(calibration, robust, **args)
        augmented = simulate_family(richer, robust, **args)
        assert original.source_series_id == augmented.source_series_id
        ids_seen.add(augmented.source_series_id)
        selected = expanded.set_index(["series_id", "session"]).loc[
            (augmented.source_series_id, augmented.source_session)
        ]
        assert (augmented.base_beta, augmented.base_residual_scale) == (
            selected.beta_after,
            selected.residual_mad,
        )
    assert ids_seen == {303, 304}


def test_return_floor_applies_to_both_total_returns_and_never_clips(
    calibration, settings
):
    kwargs = {"family_id": "floor", "path_ids": {"N": 10}, "seed": 1}
    with pytest.raises(ValueError, match="simple total return .* for market"):
        simulate_family(calibration, replace(settings, risk_free_return=-1), **kwargs)
    calibration.records.loc[0, "residual_sd"] = 2.0
    with pytest.raises(ValueError, match="simple total return .* for N path"):
        simulate_family(calibration, settings, **kwargs)
    # The very same path with ample RF has feasible total returns and genuine
    # excess returns below -1. Censoring those would change the specified DGP.
    result = simulate_family(
        calibration, replace(settings, risk_free_return=10), **kwargs
    )
    excess = result.history.at_session_closes().stock_excess
    assert excess.min() < -1 and (excess + 10 >= -1).all()


def test_replacing_beta_dynamics_preserves_other_paths_and_shared_draws(
    calibration, settings
):
    # This test law has a known beta offset and no changed residual process.
    def offset_beta(inputs):
        path = normal(inputs)
        return replace(path, beta=path.beta + 0.2)

    scenario = replace(settings, beta_jump_probability=0)
    requests = [FamilyRequest("replace-beta", 19, IDS)]
    baseline = partial(simulate_family, calibration, scenario)
    alternative = partial(
        simulate_family,
        calibration,
        scenario,
        mechanisms={"B": offset_beta},
        dgp_id="offset-beta-fixture",
        dgp_version="offset-0.2/v1",
        component_settings={"B.beta_offset": 0.2},
    )
    (original,) = run_monte_carlo(baseline, requests)
    (changed,) = run_monte_carlo(alternative, requests)
    (replayed,) = run_monte_carlo(alternative, requests)
    assert changed.generation_id == replayed.generation_id != original.generation_id
    assert original.innovation_group_id == changed.innovation_group_id
    assert original.history.market_id == changed.history.market_id
    assert original.history.calendar.clock_id == changed.history.calendar.clock_id
    pd.testing.assert_index_equal(
        original.history.series_ids, changed.history.series_ids
    )
    old_rows = original.history.at_session_closes().set_index(["series_id", "session"])
    new_rows = changed.history.at_session_closes().set_index(["series_id", "session"])
    ids = original.path_manifest.set_index("mechanism").series_id
    for mechanism in ("N", "O", "V"):
        assert_frame_equal(old_rows.loc[ids[mechanism]], new_rows.loc[ids[mechanism]])
        assert_frame_equal(
            original.truth.query("mechanism == @mechanism"),
            changed.truth.query("mechanism == @mechanism"),
        )
    beta_path = new_rows.loc[ids["B"]]
    np.testing.assert_allclose(
        beta_path.stock_excess - old_rows.loc[ids["B"]].stock_excess,
        0.2 * beta_path.market_excess,
        atol=1e-17,
    )
    assert original.base_beta == changed.base_beta
    assert original.source_session == changed.source_session
    assert original.source_series_id == changed.source_series_id
    with pytest.raises(ValueError, match="explicit changed DGP"):
        run_monte_carlo(partial(baseline, mechanisms={"B": offset_beta}), requests)
    with pytest.raises(ValueError, match="explicit component_settings"):
        run_monte_carlo(partial(alternative, component_settings=None), requests)


def test_custom_parameters_bind_generation_even_when_no_shock_is_realized(
    calibration, settings
):
    requests = [FamilyRequest("quiet-custom", 19, IDS)]

    def configured(half_life):
        parameters = {"B.probability": 0.0, "B.sd": 0.2, "B.half_life": half_life}
        generator = partial(
            simulate_family,
            calibration,
            settings,
            mechanisms={
                "B": partial(beta_jumps, probability=0, sd=0.2, half_life=half_life)
            },
            dgp_id="quiet-custom-fixture",
            dgp_version="v1",
            component_settings=parameters,
        )
        (output,) = run_monte_carlo(generator, requests)
        parameters["B.half_life"] = 99
        assert output.component_settings["B.half_life"] == half_life
        return output

    short, long = configured(3), configured(12)
    assert_frame_equal(
        short.history.at_session_closes(), long.history.at_session_closes()
    )
    assert_frame_equal(short.truth, long.truth)
    assert short.generation_id != long.generation_id
    assert short.innovation_group_id == long.innovation_group_id


def test_innovation_distribution_is_composed_without_changing_the_family_caller(
    calibration, settings
):
    # Unit-variance Rademacher draws exercise distribution replacement without
    # adding another production DGP or assuming Gaussian tail behavior.
    def rademacher(rng, size):
        return np.where(rng.random(size) < 0.5, -1.0, 1.0)

    generator = partial(
        simulate_family,
        calibration,
        settings,
        innovations=rademacher,
        dgp_id="rademacher-fixture",
        dgp_version="v1",
        component_settings={},
    )
    requests = [FamilyRequest("distribution", 23, IDS)]
    (output,) = run_monte_carlo(generator, requests)
    (gaussian,) = run_monte_carlo(
        partial(simulate_family, calibration, settings), requests
    )
    assert output.history.market_id != gaussian.history.market_id
    assert output.innovation_group_id == gaussian.innovation_group_id
    rows = output.history.at_session_closes()
    ids = output.path_manifest.set_index("mechanism").series_id
    background = rows.loc[rows.series_id.eq(ids["N"])]
    np.testing.assert_array_equal(np.abs(background.market_excess), 0.01)
    np.testing.assert_allclose(
        np.abs(background.stock_excess - 1.25 * background.market_excess),
        0.003,
        atol=1e-17,
    )
    b_truth = output.truth.loc[output.truth.mechanism.eq("B")]
    np.testing.assert_allclose(
        np.abs(b_truth.loc[b_truth.shock_start, "beta_jump"]), settings.beta_jump_sd
    )
    with pytest.raises(ValueError, match="explicit changed DGP"):
        run_monte_carlo(
            partial(simulate_family, calibration, settings, innovations=rademacher),
            requests,
        )


def test_gjr_background_and_pulses_have_causal_replayable_truth(calibration, settings):
    from hedging.simulation.gjr import MarketFit, ParametricLaw, fit_tail_df

    # A symmetric two-point market isolates the leverage update at equal |x|.
    fit = MarketFit(0.0001, 0.00001, 0.1, 0.2, 0.7, np.array([-1.0, 1.0]), 0.0001, 0.2)
    law = ParametricLaw(fit, fit_tail_df(3.55))
    assert law.df == 4
    np.testing.assert_allclose(
        fit.variance_path(np.array([0.01, 0.01])), [0.0001, 0.00009]
    )
    np.testing.assert_allclose(
        fit.variance_path(np.array([-0.01, 0.01])), [0.0001, 0.00011]
    )
    np.testing.assert_allclose(law.hazard([0.0001, 0.00011], 0.004), [0.003, 0.008])
    config = replace(settings, sample_sessions=100, outlier_duration=1)
    mechanisms = law.mechanisms(
        outlier_probability=0.3,
        outlier_scale=3,
        volatility_probability=0.3,
        volatility_duration=3,
        volatility_multiplier=2.5,
        beta_jump_probability=0.4,
        beta_jump_sd=0.3,
        beta_half_life=1,
    )
    args = dict(
        family_id="gjr-fixture",
        seed=19,
        background=law.background,
        mechanisms=mechanisms,
        dgp_id=law.dgp_id,
        dgp_version=law.dgp_version,
        component_settings=law.parameters(),
    )
    full = simulate_family(calibration, config, path_ids=IDS, **args)
    short = simulate_family(
        calibration,
        replace(config, sample_sessions=65),
        path_ids={"O": IDS["O"]},
        **args,
    )
    short.verify()
    o = full.truth.loc[full.truth.mechanism.eq("O")]
    assert_frame_equal(
        short.truth.reset_index(drop=True),
        o.iloc[: len(short.truth)].reset_index(drop=True),
    )
    assert o.shock_start.any()
    assert (o.additive_shock.ne(0) == o.shock_start).all()
    assert o.loc[o.shock_start, "additive_shock"].abs().nunique() == o.shock_start.sum()
    observed = full.history.at_session_closes().merge(
        full.truth, on=["series_id", "session"]
    )
    assert "market_variance" not in full.history.at_session_closes()
    for _, rows in observed.groupby("series_id"):
        np.testing.assert_allclose(
            fit.variance_path(rows.market_excess), rows.market_variance
        )
    innovations = (
        observed.stock_excess
        - observed.true_beta * observed.market_excess
        - observed.additive_shock
    ) / observed.residual_multiplier
    piv = observed.assign(innovation=innovations).pivot(
        index="session", columns="mechanism", values="innovation"
    )
    for state in ("O", "B", "V"):
        np.testing.assert_allclose(piv[state], piv.N, atol=1e-15)
    assert (
        np.diff(full.truth.query("mechanism=='V' and shock_start").session) >= 3
    ).all()
