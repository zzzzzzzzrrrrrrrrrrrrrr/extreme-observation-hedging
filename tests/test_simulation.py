"""Counterexamples for paired mechanism generation and observable/truth isolation."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from hedging.simulation.gaussian import SimulationSettings, simulate_family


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


def test_signed_shocks_have_fixed_magnitudes_and_residual_episodes_do_not_overlap(
    calibration, settings
):
    settings = replace(
        settings,
        shock_protocol="nonoverlap_signed",
        outlier_probability=1.0,
        volatility_probability=1.0,
        beta_jump_probability=1.0,
    )
    family = simulate_family(
        calibration, settings, family_id="signed", path_ids=IDS, seed=23
    )
    assert family.dgp_version == "simulate_family/nonoverlap-signed/v1"
    outliers = family.truth.loc[family.truth.mechanism.eq("O")]
    volatility = family.truth.loc[family.truth.mechanism.eq("V")]
    jumps = family.truth.loc[family.truth.mechanism.eq("B")]
    for rows, duration in (
        (outliers, settings.outlier_duration),
        (volatility, settings.volatility_duration),
    ):
        assert rows.loc[rows.shock_start, "session"].tolist() == list(
            range(1, 37, duration)
        )
    magnitudes = outliers.additive_shock.abs()
    np.testing.assert_allclose(magnitudes, 0.003 * settings.outlier_scale)
    np.testing.assert_array_equal(
        outliers.additive_shock.to_numpy()[::2],
        outliers.additive_shock.to_numpy()[1::2],
    )
    np.testing.assert_array_equal(volatility.residual_multiplier, 2.5)
    np.testing.assert_array_equal(jumps.beta_jump.abs(), settings.beta_jump_sd)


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
        assert artifact.attrs == {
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
