"""Independent diffusion equations, causal draws and paired intervention oracles."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hedging.domain import TradingCalendar
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.diffusion import (
    ConditionalDDPM,
    DiffusionFamily,
    load_model,
    prepare_training_data,
    save_model,
)


def config(**changes):
    return (
        dict(
            context=20,
            hidden_width=4,
            learning_rate=0.0005,
            schedule="linear",
            steps=8,
            max_updates=3,
            checkpoint_every=2,
            batch_size=4,
            seed=17,
        )
        | changes
    )


class Denoiser:
    def __init__(self):
        self.batches = []

    def partial_fit(self, x, y):
        self.batches.append((x.copy(), y.copy()))
        return self

    def predict(self, x):
        return 0.01 * x[:, -4] + 0.005 * x[:, 7]


def model(**changes):
    fitted = ConditionalDDPM(config(**changes), 0.02, 0.1, 0.01, np.zeros((3, 20)))
    fitted.network = Denoiser()
    return fitted


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
def test_reverse_step_matches_conditional_gaussian_posterior(schedule):
    fitted = model(schedule=schedule)
    clean = np.array([-0.8, 0.2, 1.1])
    epsilon = np.array([0.1, -0.4, 0.5])
    for t in (0, 1, 7):
        previous = np.prod(1 - fitted.beta[:t])
        cumulative = previous * (1 - fitted.beta[t])
        noisy = np.sqrt(cumulative) * clean + np.sqrt(1 - cumulative) * epsilon
        expected_mean = (
            np.sqrt(previous) * fitted.beta[t] * clean
            + np.sqrt(1 - fitted.beta[t]) * (1 - previous) * noisy
        ) / (1 - cumulative)
        actual = fitted.reverse_step(noisy, t, epsilon, np.zeros(3))
        np.testing.assert_allclose(actual, expected_mean, atol=1e-12)
        expected_variance = fitted.beta[t] * (1 - previous) / (1 - cumulative)
        noisy_step = fitted.reverse_step(noisy, t, epsilon, np.ones(3))
        np.testing.assert_allclose(
            noisy_step - actual, np.sqrt(expected_variance), atol=1e-12
        )
    assert fitted.posterior_variance[0] == 0


def test_draws_are_family_local_and_future_market_cannot_change_a_prefix():
    fitted = model()
    rng = np.random.default_rng(31)
    market = rng.normal(0, 0.01, (3, 5))
    previous = rng.normal(0, 0.01, (3, 20))
    seeds = [41, 2, 73]
    expected = fitted.draw(market, previous, seeds)
    separate = np.concatenate(
        [fitted.draw(market[i], previous[i], [seeds[i]]) for i in range(3)]
    )
    np.testing.assert_allclose(expected, separate, atol=1e-14)
    order = [2, 0, 1]
    permuted = fitted.draw(market[order], previous[order], [seeds[i] for i in order])
    np.testing.assert_allclose(expected, permuted[np.argsort(order)], atol=1e-14)
    changed = market.copy()
    changed[:, 3:] += 0.5
    np.testing.assert_allclose(
        expected[:, :3], fitted.draw(changed, previous, seeds)[:, :3]
    )
    np.testing.assert_allclose(
        expected[:, :3], fitted.draw(market[:, :3], previous, seeds)
    )
    np.testing.assert_array_equal(fitted.initial_history, np.zeros((3, 20)))
    with pytest.raises(ValueError, match="nonnegative integer seed"):
        fitted.draw(market, previous, [41, True, 73])


@pytest.mark.parametrize("convention", ["pilot", "search"])
def test_training_preserves_rng_and_checkpoint_conventions(convention):
    settings = config()
    fitted = ConditionalDDPM(
        settings, 0, 0.1, 0.01, np.zeros((2, 20)), training_convention=convention
    )
    expected_seed = (
        17
        if convention == "pilot"
        else int(np.random.SeedSequence([17, 0]).generate_state(1)[0])
    )
    assert fitted.network.random_state == expected_seed
    recorder = Denoiser()
    fitted.network = recorder
    train_x = np.arange(6 * 24, dtype=float).reshape(6, 24) / 100
    train_y = np.arange(6, dtype=float) / 10
    tune_x, tune_y = train_x[:3] + 0.2, train_y[:3] + 0.2
    checkpoints = []
    fitted.fit(
        train_x,
        train_y,
        tune_x=tune_x,
        tune_y=tune_y,
        checkpoint=lambda record, snapshot, improved: checkpoints.append(
            (record, snapshot, improved)
        ),
    )
    # A denoiser that does not learn has exactly tied checkpoint scores.
    assert [record["update"] for record, _, _ in checkpoints] == (
        [2] if convention == "pilot" else [2, 3]
    )
    assert fitted.best_update == 2
    assert [improved for _, _, improved in checkpoints] == (
        [True] if convention == "pilot" else [True, False]
    )
    assert len(recorder.batches) == 3
    assert len(fitted.network.batches) == 2
    bank_rng = np.random.default_rng(18 if convention == "pilot" else 2026120701)
    bank_rng.choice(3, size=3, replace=False)
    bank_rng.integers(8, size=3)
    bank_rng.normal(size=3)
    training_rng = (
        bank_rng
        if convention == "pilot"
        else np.random.default_rng(np.random.SeedSequence([17, 1]))
    )
    rows = (
        training_rng.choice(6, size=4, replace=True)
        if convention == "pilot"
        else training_rng.integers(6, size=4)
    )
    steps = training_rng.integers(8, size=4)
    noise = training_rng.normal(size=4)
    a = np.cumprod(1 - np.linspace(0.0001, 0.15, 8))[steps]
    noisy = np.sqrt(a) * train_y[rows] + np.sqrt(1 - a) * noise
    np.testing.assert_allclose(recorder.batches[0][0][:, 0], noisy)
    np.testing.assert_array_equal(recorder.batches[0][0][:, 7:], train_x[rows])
    np.testing.assert_allclose(recorder.batches[0][1], noise - np.sqrt(1 - a) * noisy)


def test_portable_state_and_legacy_pilot_state_load_without_research_files(tmp_path):
    fitted = model()
    market, preceding = np.zeros((1, 3)), np.zeros((1, 20))
    expected = fitted.draw(market, preceding, [31])
    path = tmp_path / "model.pkl"
    save_model(fitted, path)
    np.testing.assert_allclose(load_model(path).draw(market, preceding, [31]), expected)
    with pytest.raises(FileExistsError):
        save_model(fitted, path)
    # This is the pilot's vars(model) schema, deliberately without a format tag.
    legacy = dict(
        center=fitted.center,
        scale=fitted.scale,
        market_scale=fitted.market_scale,
        initial=fitted.initial_history,
        beta=fitted.beta,
        network=fitted.network,
        best_update=2,
    )
    restored = ConditionalDDPM.from_state_dict(legacy, pilot_config=config())
    assert restored.training_convention == "pilot" and restored.best_update == 2
    np.testing.assert_allclose(restored.draw(market, preceding, [31]), expected)
    legacy["initial"][:] = 5
    np.testing.assert_array_equal(restored.initial_history, np.zeros((3, 20)))


class Background:
    def draw(self, market, preceding_market, seeds):
        values = 0.3 * np.sin(np.arange(len(market)) * 1.1)
        return np.broadcast_to(values, (len(seeds), len(market))).copy()


class Marks:
    def __init__(self, beta=0.5):
        self.beta = beta

    def draw(self, kind, size, rng):
        amplitude, tail = {"B": (self.beta, 2), "O": (3, 0.25), "V": (3, 2)}[kind]
        return np.array([amplitude]), np.array([tail]), np.array([0])


def family():
    sessions = pd.bdate_range("2010-01-04", periods=27)
    return DiffusionFamily(
        model=Background(),
        marks=Marks(),
        marks_id="synthetic-marks",
        market=pd.Series(np.linspace(-0.01, 0.015, len(sessions)), index=sessions),
        base_beta=1.0,
        residual_scale=0.01,
        onset=22,
        previous_session=pd.Timestamp("2010-01-01"),
        preceding_market=(0.0,) * 20,
        model_id="synthetic-background",
    )


def test_family_publishes_paired_truth_and_exact_bipower_intervention():
    generator = family()
    request = FamilyRequest("fixture", 17, {state: i for i, state in enumerate("NOVB")})
    (output,) = run_monte_carlo(generator, [request])
    truth = {
        state: output.truth.loc[output.truth.mechanism == state].reset_index(drop=True)
        for state in "NOVB"
    }
    for state in "NOVB":
        np.testing.assert_array_equal(truth[state].true_beta[:22], 1)
        np.testing.assert_array_equal(truth[state].residual_multiplier[:22], 1)
        np.testing.assert_array_equal(truth[state].additive_shock[:22], 0)
    assert truth["B"].true_beta[22] == 1.5 and truth["B"].true_beta[24] == 1.25
    assert truth["V"].residual_multiplier[22] == 2
    x = generator.market.to_numpy()[:22]
    baseline = x + 0.003 * np.sin(np.arange(22) * 1.1)
    # Independent centered-covariance OLS, then the 20 adjacent residual products.
    slope = np.sum((x - x.mean()) * (baseline - baseline.mean())) / np.sum(
        (x - x.mean()) ** 2
    )
    residual = baseline - baseline.mean() - slope * (x - x.mean())
    scale = np.sqrt(np.pi / 2 * np.mean(np.abs(residual[1:] * residual[:-1])[-20:]))
    np.testing.assert_allclose(truth["O"].additive_shock[22], scale * 3)
    np.testing.assert_allclose(truth["O"].additive_shock[23], -scale * 3 / 4)
    history = output.history.at_close(generator.market.index[-1])
    assert set(history.columns).isdisjoint({"mechanism", "true_beta", "family_id"})
    changed = replace(generator, marks=Marks(beta=1.0))(
        **dict(family_id="fixture", seed=17, path_ids=dict(request.path_ids))
    )
    for state in "NOV":
        pd.testing.assert_frame_equal(
            output.truth.loc[output.truth.mechanism == state].reset_index(drop=True),
            changed.truth.loc[changed.truth.mechanism == state].reset_index(drop=True),
        )
    subset = generator(family_id="fixture", seed=17, path_ids={"O": 1})
    pd.testing.assert_frame_equal(subset.truth.reset_index(drop=True), truth["O"])
    assert subset.innovation_group_id == output.innovation_group_id


def test_family_return_floor_is_the_declared_smooth_map():
    generator = replace(family(), base_beta=200.0)
    output = generator(family_id="floor", seed=3, path_ids={"N": 0})
    actual = output.history.at_close(generator.market.index[-1]).stock_excess.to_numpy()
    raw = 200 * generator.market.to_numpy() + 0.003 * np.sin(np.arange(27) * 1.1)
    bounded = raw < -0.95
    expected = -1 + 0.05 / (1 + (-0.95 - raw[bounded]) / 0.05)
    np.testing.assert_allclose(actual[bounded], expected)
    np.testing.assert_allclose(actual[~bounded], raw[~bounded])
    assert (actual > -1).all()


def preparation_inputs():
    sessions = pd.bdate_range("2008-09-01", periods=120)
    rng = np.random.default_rng(29)
    residuals = pd.DataFrame(
        rng.normal(0, 0.3, (120, 2)), index=sessions, columns=[7, 3]
    )
    market = pd.Series(rng.normal(0, 0.01, 120), index=sessions)
    settings = dict(
        calendar=TradingCalendar(sessions),
        train_start=sessions[0],
        train_end=sessions[89],
        tune_start=sessions[90],
        tune_end=sessions[-1],
        context=20,
        admission_context=60,
        initial_seed=41,
        initial_history_size=7,
        initial_history_policy="exact",
    )
    return residuals, market, settings


def test_preparation_fits_scales_and_initial_histories_only_on_training():
    residuals, market, settings = preparation_inputs()
    residuals.iloc[25, 0] = np.nan
    prepared = prepare_training_data(residuals, market, **settings)
    # Enumerate complete dated windows independently, without stride tricks.
    expected_keys = []
    expected_target = []
    for t in range(60, 90):
        for stock in residuals.columns:
            if residuals[stock].iloc[t - 60 : t + 1].notna().all():
                expected_keys.append((residuals.index[t], stock))
                expected_target.append(residuals[stock].iloc[t])
    assert prepared.train_keys.tolist() == expected_keys
    transformed = np.arcsinh(expected_target)
    assert prepared.center == transformed.mean()
    assert prepared.scale == transformed.std()
    assert prepared.market_scale == market.iloc[:90].to_numpy().std()
    chosen = np.random.default_rng(41).choice(len(expected_keys), 7, replace=False)
    assert prepared.initial_keys.tolist() == [expected_keys[i] for i in chosen]
    for (session, stock), history in zip(
        prepared.initial_keys, prepared.initial_history, strict=True
    ):
        t = residuals.index.get_loc(session)
        np.testing.assert_array_equal(history, residuals[stock].iloc[t - 20 : t])
    changed_residuals, changed_market = residuals.copy(), market.copy()
    changed_residuals.iloc[90:] = changed_residuals.iloc[90:] * 20 + 4
    changed_market.iloc[90:] = changed_market.iloc[90:] * 10 - 0.2
    changed = prepare_training_data(changed_residuals, changed_market, **settings)
    for name in ("center", "scale", "market_scale"):
        assert getattr(changed, name) == getattr(prepared, name)
    for name in ("train_x", "train_y", "initial_history"):
        np.testing.assert_array_equal(getattr(changed, name), getattr(prepared, name))
    assert changed.initial_keys.equals(prepared.initial_keys)


def test_preparation_does_not_compress_a_missing_session():
    residuals, market, settings = preparation_inputs()
    missing = residuals.index[45]
    prepared = prepare_training_data(
        residuals.drop(index=missing), market, **(settings | {"admission_context": 20})
    )
    positions = residuals.index.get_indexer(
        prepared.train_keys.get_level_values("session")
    )
    assert not ((positions >= 45) & (positions <= 65)).any()
    assert 44 in positions and 66 in positions
    # A missing training-market value is an explicit failure, not scale imputation.
    with pytest.raises(ValueError, match="complete finite market returns"):
        prepare_training_data(residuals, market.drop(index=missing), **settings)


def test_common_admission_keeps_context_candidates_on_identical_targets_and_history_bank():
    residuals, market, settings = preparation_inputs()
    residuals.iloc[25, 0] = np.nan
    short = prepare_training_data(residuals, market, **settings)
    long = prepare_training_data(residuals, market, **(settings | {"context": 60}))
    assert short.train_keys.equals(long.train_keys) and short.tune_keys.equals(
        long.tune_keys
    )
    assert short.initial_keys.equals(long.initial_keys)
    np.testing.assert_array_equal(short.train_y, long.train_y)
    np.testing.assert_array_equal(short.tune_y, long.tune_y)
    np.testing.assert_array_equal(short.train_x[:, :20], long.train_x[:, 40:60])
    np.testing.assert_array_equal(short.train_x[:, -4:], long.train_x[:, -4:])
    np.testing.assert_array_equal(short.initial_history, long.initial_history[:, -20:])
    t = market.index.get_loc(short.train_keys[0][0])
    expected_rms = (
        np.sqrt(np.mean(market.iloc[t - 20 : t].to_numpy() ** 2)) / short.market_scale
    )
    assert short.train_x[0, -1] == expected_rms


def test_initial_bank_policy_is_explicit_and_roles_cannot_overlap():
    residuals, market, settings = preparation_inputs()
    enlarged = settings | {"initial_history_size": 1000}
    with pytest.raises(ValueError, match="exact initialization bank"):
        prepare_training_data(residuals, market, **enlarged)
    capped = prepare_training_data(
        residuals, market, **(enlarged | {"initial_history_policy": "up_to"})
    )
    assert len(capped.initial_history) == len(capped.train_y)
    with pytest.raises(ValueError, match="ordered disjoint"):
        prepare_training_data(
            residuals, market, **(settings | {"tune_start": settings["train_end"]})
        )
