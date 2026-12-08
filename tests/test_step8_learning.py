"""Consequential checks for the aligned fixed-market Step 8 model comparisons."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hedging.domain import TradingCalendar, prepare_observations
from hedging.models import Experiment, Signals
from hedging.models.training import prepare_population
from hedging.samples import SamplePlan, build_samples
from hedging.simulation.api import SimulationOutput
from hedging.models.methods.step8_learning import fit_suite
from hedging.models.methods.step8_learning.populations import (
    align_weights,
    measured_prior,
    shift_prior,
)


UNIFORM = dict.fromkeys("NOVB", 0.25)
TARGET = {"N": 0.4, "O": 0.25, "V": 0.25, "B": 0.1}


def role_frame(role, n, seed):
    rng = np.random.default_rng(seed)
    k = np.arange(n) % 4
    a = rng.normal(0.9, 0.35, n)
    z = rng.normal(size=n)
    w = (1 + k) if role in ("cal", "test") else 1.0
    df = pd.DataFrame(
        dict(
            stock_id=f"stock-{role}",
            series_id=[f"{role}-{j:03d}" for j in range(n)],
            session=10,
            family_id=role,
            innovation_group_id=f"noise-{role}",
            mechanism=np.array(list("NOVB"))[k],
            signal=z,
            beta_before=a,
            true_beta_h2=a + 0.05 * z * k,
            true_beta_h3=a + 0.08 * z * k,
            base_weight=w,
            is_extreme=np.abs(z) > 1.2,
        )
    )
    # V's eligible three-session forecast population has half as many outcomes.
    df.loc[np.arange(n) % 8 == 2, "true_beta_h3"] = np.nan
    return df


def test_label_shift_has_known_odds_and_preserves_within_class_weights():
    source = np.full(4, 0.25)
    target = np.array(list(TARGET.values()))
    q = np.array([[0.4, 0.1, 0.3, 0.2], source])
    shifted = shift_prior(q, source, target)
    np.testing.assert_allclose(
        shifted[0], [0.16 / 0.28, 0.025 / 0.28, 0.075 / 0.28, 0.02 / 0.28]
    )
    np.testing.assert_allclose(shifted[1], target)
    y = np.repeat(np.arange(4), 2)
    w = np.arange(1, 9, dtype=float)
    aligned = align_weights(y, w, target)
    np.testing.assert_allclose(measured_prior(y, aligned), target)
    np.testing.assert_allclose(aligned[::2] / aligned[1::2], w[::2] / w[1::2])
    with pytest.raises(ValueError, match="support"):
        align_weights(y[y > 0], w[y > 0], target)


def miniature_output(frame, clock):
    """One draw per synthetic stock. Only its returns are visible to the feature builder."""
    ids = frame.series_id
    role = frame.family_id.iloc[0]
    keys = pd.MultiIndex.from_product(
        [ids, clock.sessions], names=["series_id", "session"]
    ).to_frame(index=False)
    by_id = frame.set_index("series_id")
    stock = keys.assign(
        excess_return=keys.series_id.map(by_id.signal),
        status="observed",
        available_at=keys.session,
        is_terminal=False,
    )
    market = pd.DataFrame(
        dict(
            session=clock.sessions,
            excess_return=0.0,
            status="observed",
            available_at=clock.sessions,
        )
    )
    history = prepare_observations(clock, ids, stock, market, market_id="market")
    paths = frame[["series_id", "family_id", "mechanism"]].assign(
        first_session=10,
        first_signal_session=10,
        last_session=55,
        clock_id=clock.clock_id,
    )
    truth = keys.merge(paths[["series_id", "family_id", "mechanism"]], on="series_id")
    truth["true_beta"] = np.select(
        [truth.session.eq(31), truth.session.eq(55)],
        [
            truth.series_id.map(by_id.true_beta_h2),
            truth.series_id.map(by_id.true_beta_h3),
        ],
        default=truth.series_id.map(by_id.beta_before),
    )
    return SimulationOutput(
        history,
        truth,
        f"fixture-{role}",
        paths,
        role,
        dgp_id="analytic-stock-law",
        dgp_version="v1",
        innovation_group_id=f"noise-{role}",
    )


@pytest.fixture(scope="module")
def native_run():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "notebooks"))
        api = import_module("step8_model_experiment")
    roles = {
        "train": "training",
        "tune": "tuning",
        "cal": "probability_calibration",
        "test": "final_evaluation",
    }
    frames = [role_frame(role, 96, seed) for seed, role in enumerate(roles)]
    clock = TradingCalendar([10, 20, 31, 55], previous_session=5)
    draws = [miniature_output(frame, clock) for frame in frames]
    plan = SamplePlan(
        pd.concat([d.path_manifest for d in draws]),
        family_splits=roles,
        calendars=[clock],
    )
    spec = "observed-stock-return-and-initial-beta/v1"
    experiment = Experiment(
        "test-hedge",
        plan.plan_id,
        draws[0].dgp_id,
        draws[0].dgp_version,
        spec,
        "weighted",
    )
    groups = {"full": ("beta_before", "signal"), "base": ("beta_before",)}
    populations = {}
    for role, frame, draw in zip(
        ("training", "tuning", "calibration", "test"), frames, draws, strict=True
    ):

        def observations(history, anchors=frame.set_index("series_id").beta_before):
            facts = history.at_session_closes()
            return facts[["series_id", "session"]].assign(
                beta_before=facts.series_id.map(anchors), signal=facts.stock_excess
            )

        features = draw.feature_artifact(observations, feature_spec_id=spec)
        sample = build_samples(
            features,
            draw.truth,
            clock,
            reference=features,
            plan=plan,
            path_ids=frame.series_id,
            feature_columns=groups["full"],
            first_signal=10,
            last_signal=10,
            last_target=55,
        )
        populations[role] = prepare_population(
            [sample],
            plan=plan,
            experiment=experiment,
            role=roles[draw.family_id],
            windows=(10, 10, 55),
            weights=frame.set_index(["series_id", "session"]).base_weight,
            path_ids=frame.series_id,
            feature_columns=groups["full"],
        )
    suite = fit_suite(
        *frames[:3],
        feature_groups=groups,
        target_prior=TARGET,
        feature_spec_id=spec,
        native=api.SharedFits(plan, populations),
    )
    return (
        frames,
        suite,
        api,
        Signals(
            features,
            clock,
            draws[-1].generation_id,
            spec,
            feature_columns=groups["full"],
        ),
    )


@pytest.fixture(scope="module")
def trained(native_run):
    return native_run[:2]


def test_native_records_match_selected_levels_and_named_gate_on_declared_clock(
    native_run,
):
    frames, suite, api, signals = native_run
    records = api.forecast_records(suite, signals, target_prior_id="sensitivity")
    posterior = api.posterior_for(
        suite, signals, target_prior_id="sensitivity", group="full"
    )
    dense = suite.predict(frames[-1])
    for state in "NOVB":
        np.testing.assert_allclose(
            posterior.rows.query("signal_session == 10")[state], dense[f"p_{state}"]
        )
    for method, record in records.items():
        assert record.method_id == f"sensitivity_{method}"
        levels = record.rows.query("signal_session == 10").pivot(
            index="series_id", columns="horizon", values="beta_level"
        )
        for h in (2, 3):
            np.testing.assert_allclose(
                levels.loc[frames[-1].series_id, h], dense[f"{method}_h{h}"], rtol=1e-12
            )
        end = record.rows.query("signal_session == 55")
        assert end.status.eq("outside_clock").all() and end.beta_level.isna().all()


def test_bank_preserves_causal_forecast_anchor_and_measured_populations(trained):
    frames, suite = trained
    frame = frames[-1]
    bank = suite.groups["full"]
    assert set(bank.classifiers) == {"cart", "logit", "gbdt", "forest"}
    assert set(bank.experts) == {"ridge", "huber", "gbdt"}
    pred = suite.predict(frame, all_models=True)
    np.testing.assert_allclose(pred[[f"p_{s}" for s in "NOVB"]].sum(axis=1), 1.0)
    # Hand-reconstruct a two-day forecast from calibrated probabilities and
    # independently computed, state-conditioned forecast corrections.
    row = frame.iloc[[2]]
    x = row[list(bank.columns)].to_numpy(float)
    expected = row.beta_before.iloc[0] + sum(
        pred.iloc[2][f"p_{s}"] * head.predict(x)[0]
        for s, head in zip("NOVB", bank.experts[bank.best_expert][2], strict=True)
    )
    assert expected == pytest.approx(pred.mixture_h2.iloc[2])
    observed = frame.drop(
        columns=["stock_id", "mechanism", "true_beta_h2", "true_beta_h3"]
    )
    pd.testing.assert_frame_equal(suite.predict(observed), suite.predict(frame))
    missing = frame.copy()
    missing.loc[0, "signal"] = np.nan
    assert suite.predict(missing).iloc[0].isna().all()
    check = suite.evaluate(frame)
    priors = check["priors"].query("group == 'full'")

    def prior(stage, h):
        return (
            priors.query("population == @stage and horizon == @h")
            .set_index("mechanism")["prior"]
            .reindex(list("NOVB"))
        )

    np.testing.assert_allclose(prior("calibration_base", 0), [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(
        prior("calibration_effective", 0), list(UNIFORM.values())
    )
    np.testing.assert_allclose(
        prior("direct_training_effective", 3), list(TARGET.values())
    )
    assert prior("direct_training_base", 3)["V"] < prior("direct_training_base", 2)["V"]
    assert set(check["classifiers"].subset) == {"all", "extreme"}
    assert check["ablations"].query("group == 'full'").mse_minus_full.eq(0).all()
    assert check["reliability"].observed_frequency.between(0, 1).all()


@pytest.mark.parametrize("identity", ["stock_id", "family_id", "innovation_group_id"])
def test_independent_test_rejects_each_kind_of_shared_draw(trained, identity):
    frames, suite = trained
    contaminated = frames[3].copy()
    contaminated.loc[0, identity] = frames[1].loc[0, identity]
    with pytest.raises(ValueError, match=identity):
        suite.evaluate(contaminated)


def test_forbidden_predictor_rejected_before_fit():
    frame = role_frame("train", 4, 1)
    with pytest.raises(ValueError, match="observable"):
        fit_suite(
            frame,
            frame,
            frame,
            feature_groups={"full": ("true_beta_h2",)},
            target_prior=UNIFORM,
            native=None,
        )
