"""Exercise the real model handoff on independent synthetic families, without provider access."""

from dataclasses import replace
from pathlib import Path
import pickle
import re

import numpy as np
import pandas as pd
import pytest

from hedging.models import Experiment, Signals
from hedging.models.combination import combine_forecasts
from hedging.models.api import Probabilities
from hedging.models.methods.state import fit_classifier
from hedging.models.methods.state import GaussianNaiveBayes, LogisticClassifier
from hedging.models.methods.regressors.ridge import RidgeRegressor
from hedging.models.methods.direct_beta import fit_direct
from hedging.models.methods.conditional_beta import fit_experts
from hedging.models.prior_adjustment import adjust_prior
from hedging.models.methods.calibration import fit_temperature
from hedging.models.training import prepare_population
from hedging.domain import MECHANISMS
from hedging.features import FEATURE_COLUMNS
from hedging.samples import build_samples


@pytest.fixture(scope="module")
def example():
    # The team example creates four independent family roles using toy calibration data.
    guide = Path(__file__).resolve().parents[1] / "docs" / "reference-simulation.md"
    scope = {}
    for code in re.findall(r"^```python\n(.*?)^```$", guide.read_text(), re.M | re.S):
        exec(compile(code, str(guide), "exec"), scope)
    plan = scope["plan"]
    make_features = scope["observable_features"]
    window = scope["window"]
    feature_id = scope["feature_spec"]
    experiment = Experiment(
        "synthetic-integration",
        plan.plan_id,
        scope["family"].dgp_id,
        scope["family"].dgp_version,
        feature_id,
        "unit-base-v1",
    )
    populations, batches = {}, {}
    for name, family in scope["families"].items():
        role = plan.family_splits[name]
        features = family.feature_artifact(make_features, feature_spec_id=feature_id)
        batch = build_samples(
            features,
            family.truth,
            family.history.calendar,
            reference=features,
            plan=plan,
            path_ids=family.path_manifest.series_id,
            feature_columns=FEATURE_COLUMNS,
            first_signal=window[0],
            last_signal=window[1],
            last_target=window[2],
        )
        batches[role] = batch
        populations[role] = prepare_population(
            [batch],
            plan=plan,
            experiment=experiment,
            role=role,
            windows=window,
            weights=1.0,
        )
    return scope, populations, batches


@pytest.mark.parametrize(
    "algorithm", [LogisticClassifier(0.2), GaussianNaiveBayes(1e-9)]
)
def test_independent_family_chain_then_infer_using_only_real_format_observations(
    example,
    algorithm,
):
    scope, pops, _ = example
    train = pops["training"]
    calibration = pops["probability_calibration"]
    target = {"N": 0.4, "O": 0.25, "V": 0.25, "B": 0.1}
    candidates = dict(predictors=("market_excess", "beta_before"))
    classifier = fit_classifier(
        train, algorithm=algorithm, model_id="synthetic-A", **candidates
    )
    experts = fit_experts(
        train, algorithm=RidgeRegressor(0.2), model_id="synthetic-B", **candidates
    )
    direct = fit_direct(
        train,
        algorithm=RidgeRegressor(0.2),
        model_id="synthetic-direct",
        target_prior=target,
        target_prior_id="toy-target",
        **candidates,
    )
    scored = [classifier.predict(s) for s in calibration.signals()]
    temperature = fit_temperature(
        calibration,
        scored,
        training=train,
        training_rows=classifier.admitted,
        plan=scope["plan"],
        calibrator_id="toy-T",
        temperature_bounds=(0.25, 4.0),
        alignment="class_reweight",
    )
    # This batch contains only observable features from the guide's synthetic dated
    # raw observations. It has neither a generation ID nor a known beta/state.
    real = Signals(
        scope["real_features"],
        scope["observed"].calendar,
        "mock-observed-source",
        scope["feature_spec"],
    )
    raw = classifier.predict(real)
    adjusted = adjust_prior(
        temperature.apply(raw), target_prior=target, target_prior_id="toy-target"
    )
    mixture = combine_forecasts(
        adjusted, experts.predict(real), method_id="synthetic-mixture"
    )
    direct_result = direct.predict(real)
    expected = [
        "source_id",
        "clock_id",
        "series_id",
        "signal_session",
        "horizon",
        "target_session",
    ]
    pd.testing.assert_frame_equal(mixture.rows[expected], direct_result.rows[expected])
    for out in (mixture, direct_result):
        assert len(out.rows) == 2 * len(real.rows)
        assert out.rows.status.eq("available").any()
        assert np.array_equal(
            out.rows.beta_level.notna(), out.rows.status.eq("available")
        )
        assert out.rows.target_session.isna().any()
    assert set(temperature.admitted.family_id).isdisjoint(classifier.admitted.family_id)
    assert temperature.calibration_effective_prior == pytest.approx(
        classifier.training_prior
    )
    # A different future feature must not refit a transformation on the inference batch.
    modified = real.rows.copy()
    last = modified.session.max()
    modified.loc[modified.session.eq(last), "market_excess"] = 0.9
    later = replace(real, rows=modified, source_id="mock-revised-future")
    for model in (classifier, experts, direct):
        early = model.predict(real).rows
        revised = model.predict(later).rows
        cols = ["beta_level"] if "beta_level" in early else list(MECHANISMS)
        index = early.signal_session.lt(last)
        assert early.loc[index, "status"].eq("available").any()
        pd.testing.assert_frame_equal(early.loc[index, cols], revised.loc[index, cols])
    # A teammate can reload a trusted local fit with its own scaler and measured priors.
    restored_a, restored_t, restored_direct = pickle.loads(
        pickle.dumps((classifier, temperature, direct))
    )
    pd.testing.assert_frame_equal(
        restored_t.apply(restored_a.predict(real)).rows, temperature.apply(raw).rows
    )
    pd.testing.assert_frame_equal(
        restored_direct.predict(real).rows, direct_result.rows
    )
    assert set(pops) == {
        "training",
        "tuning",
        "probability_calibration",
        "final_evaluation",
    }
    for role in ("tuning", "probability_calibration", "final_evaluation"):
        with pytest.raises(ValueError, match="training"):
            fit_classifier(
                pops[role], algorithm=algorithm, model_id="wrong", **candidates
            )
    with pytest.raises(ValueError, match="calibration"):
        fit_temperature(
            train,
            scored,
            training=train,
            training_rows=classifier.admitted,
            plan=scope["plan"],
            calibrator_id="wrong",
            temperature_bounds=(0.1, 4.0),
            alignment="verify",
        )


def test_role_keys_weights_and_target_clocks_are_verified_at_delivery(example):
    scope, pops, batches = example
    train, batch = pops["training"], batches["training"]
    args = dict(
        plan=scope["plan"],
        experiment=train.experiment,
        role="training",
        windows=scope["window"],
    )
    keys = pd.MultiIndex.from_frame(batch.features[["series_id", "session"]])
    weights = pd.Series(np.arange(len(keys)) + 1.0, index=keys)
    ordered = prepare_population([batch], weights=weights, **args)
    reordered = prepare_population([batch], weights=weights.iloc[::-1], **args)
    assert ordered.population_id == reordered.population_id != train.population_id
    assert ordered.weights.equals(reordered.weights)
    with pytest.raises(ValueError, match="weight"):
        prepare_population([batch], weights=weights.iloc[1:], **args)
    with pytest.raises(ValueError):
        prepare_population([batches["final_evaluation"]], weights=1.0, **args)
    bad_targets = batch.targets.copy()
    bad_targets.loc[0, "target_session_3"] = bad_targets.loc[0, "target_session_2"]
    with pytest.raises(ValueError, match="horizon"):
        prepare_population([replace(batch, targets=bad_targets)], weights=1.0, **args)


def test_temperature_population_prior_reweighting_and_optimum_against_hand_scores(
    example,
):
    scope, pops, batches = example
    population = pops["probability_calibration"]
    (signal,) = population.signals()
    train = {"B": 0.4, "N": 0.1, "V": 0.3, "O": 0.2}
    raw_rows = signal.rows[["series_id", "session"]].rename(
        columns={"session": "signal_session"}
    )
    raw_rows["status"] = "available"
    # For every class, three of four predictions favour the correct class.
    # Unscaled scores assign .6 to the favoured class and .4/3 to each other.
    # Weighted NLL therefore has its optimum at transformed favoured mass .75.
    rank = population.targets.groupby("mechanism").cumcount()
    labels = pd.Index(MECHANISMS).get_indexer(population.targets.mechanism)
    favoured = (labels + rank.mod(4).eq(0).to_numpy()) % 4
    for index, state in enumerate(MECHANISMS):
        raw_rows[state] = np.where(favoured == index, 0.6, 0.4 / 3)

    def training_evidence(prior):
        batch = batches["training"]
        keys = ["series_id", "session"]
        weights = batch.targets.set_index(keys).mechanism.map(prior)
        training = prepare_population(
            [batch],
            plan=scope["plan"],
            experiment=population.experiment,
            role="training",
            windows=scope["window"],
            weights=weights,
        )
        evidence = training.audit.assign(
            mechanism=training.targets.mechanism,
            base_weight=training.weights,
            effective_weight=training.weights,
        )
        return dict(training=training, training_rows=evidence, plan=scope["plan"])

    evidence = training_evidence(train)
    raw = Probabilities(
        signal,
        population.experiment,
        "known-score",
        raw_rows,
        train,
        training_population_id=evidence["training"].population_id,
    )
    args = dict(calibrator_id="known", temperature_bounds=(0.25, 4.0), **evidence)
    with pytest.raises(ValueError, match="priors differ"):
        fit_temperature(population, [raw], alignment="verify", **args)
    fit = fit_temperature(population, [raw], alignment="class_reweight", **args)
    assert fit.base_prior == pytest.approx(dict.fromkeys(MECHANISMS, 0.25))
    assert fit.calibration_effective_prior == pytest.approx(train)
    assert fit.temperature == pytest.approx(np.log(4.5) / np.log(9), abs=2e-5)
    transformed = fit.apply(raw)
    assert transformed.stage == "calibrated"
    assert transformed.rows[list(MECHANISMS)].max(axis=1).to_numpy() == pytest.approx(
        0.75, abs=2e-5
    )
    with pytest.raises(TypeError):
        fit.calibration_effective_prior["N"] = 0.9
    tiny = prepare_population(
        [batches["probability_calibration"]],
        plan=scope["plan"],
        experiment=population.experiment,
        role=population.role,
        windows=scope["window"],
        weights=1e-312,
    )
    rare_train = {"N": 1e-15, "O": 0.4, "V": 0.3, "B": 0.3 - 1e-15}
    rare_evidence = training_evidence(rare_train)
    rare_fit = fit_temperature(
        tiny,
        [
            replace(
                raw,
                training_prior=rare_train,
                training_population_id=rare_evidence["training"].population_id,
            )
        ],
        alignment="class_reweight",
        **(args | rare_evidence),
    )
    assert rare_fit.calibration_effective_prior["N"] == pytest.approx(
        1e-15, rel=1e-8, abs=0
    )
    with pytest.raises(ValueError, match="keys"):
        fit_temperature(population, [raw, raw], alignment="class_reweight", **args)
    with pytest.raises(ValueError):
        fit.apply(replace(raw, model_id="other", rows=raw.rows.copy()))
    changed_schema = replace(
        raw.signals, feature_columns=raw.signals.feature_columns[::-1]
    )
    with pytest.raises(ValueError, match="schema"):
        fit.apply(replace(raw, signals=changed_schema))
    # Still valid masses, but no longer the raw delivery whose source was bound.
    raw.rows.loc[0, list(MECHANISMS)] = [1.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="changed after"):
        fit.apply(raw)
    with pytest.raises(ValueError, match="changed after"):
        fit_temperature(population, [raw], alignment="class_reweight", **args)


def test_first_stage_admission_uses_keyed_loss_windows_and_frozen_families(example):
    scope, populations, batches = example
    plan = scope["plan"]
    cal = populations["probability_calibration"]
    supplied = batches["training"].targets.set_index(["series_id", "session"])
    # Different weights *within* every state. Swapping two such weights
    # preserves class totals, sample identity and every declared prior.
    weights = supplied.groupby("mechanism").cumcount().astype(float) + 1
    train = prepare_population(
        [batches["training"]],
        plan=plan,
        experiment=cal.experiment,
        role="training",
        windows=scope["window"],
        weights=weights,
    )
    model = fit_classifier(
        train,
        algorithm=LogisticClassifier(0.5),
        predictors=("market_excess",),
        model_id="weighted",
    )
    raw = model.predict(cal.signals()[0])
    fit = fit_temperature(
        cal,
        [raw],
        plan=plan,
        training=train,
        training_rows=model.admitted,
        calibrator_id="T",
        temperature_bounds=(0.25, 4),
        alignment="class_reweight",
    )
    calibrated = fit.apply(raw)

    def verify(
        training_rows=model.admitted, cal_rows=fit.admitted, delivery=calibrated
    ):
        train.verify_first_stage_admission(
            cal,
            plan=plan,
            training_rows=training_rows,
            calibration_rows=cal_rows,
            probabilities=delivery,
        )

    verify(training_rows=model.admitted.iloc[::-1], cal_rows=fit.admitted.iloc[::-1])
    swapped = model.admitted.copy()
    same_class = swapped.index[swapped.mechanism.eq("N")][:2]
    values = swapped.loc[same_class, "effective_weight"].to_numpy(copy=True)
    assert values[0] != values[1]
    swapped.loc[same_class, "effective_weight"] = values[::-1]
    with pytest.raises(ValueError, match="window weights"):
        verify(training_rows=swapped)
    # A separately prescribed candidate loss can legitimately use these weights.
    registered = weights.copy()
    registered.loc[pd.MultiIndex.from_frame(swapped[["series_id", "session"]])] = (
        swapped.effective_weight.to_numpy()
    )
    train.verify_first_stage_admission(
        cal,
        plan=plan,
        training_rows=swapped,
        calibration_rows=fit.admitted,
        probabilities=calibrated,
        training_loss_weights=registered.iloc[::-1],
    )
    with pytest.raises(ValueError, match="family|families"):
        verify(cal_rows=fit.admitted.assign(family_id=model.admitted.family_id.iloc[0]))
    missing = fit.admitted.copy()
    missing["family_id"] = missing.family_id.astype("string")
    missing.loc[missing.index[0], "family_id"] = pd.NA
    with pytest.raises(ValueError, match="families"):
        verify(cal_rows=missing)
    with pytest.raises(ValueError, match="keys|population|index"):
        verify(cal_rows=pd.concat([fit.admitted, fit.admitted.iloc[[0]]]))
    other_prior = {"N": 0.7, "O": 0.1, "V": 0.1, "B": 0.1}
    with pytest.raises(ValueError, match="prior"):
        verify(delivery=replace(calibrated, calibration_effective_prior=other_prior))


def test_signal_delivery_hides_metadata_and_calibration_uses_exact_scored_inputs(
    example,
):
    scope, pops, _ = example
    pop = pops["probability_calibration"]
    (s,) = pop.signals()
    incoming = s.rows.copy()
    incoming.attrs["truth"] = pop.targets.copy()
    clean = replace(s, rows=incoming)
    assert "truth" not in clean.rows.attrs
    fitted = fit_classifier(
        pops["training"],
        predictors=("market_excess",),
        algorithm=LogisticClassifier(0.3),
        model_id="test-A",
    )
    other = clean.rows.copy()
    other.loc[0, "market_excess"] += 0.02
    raw = fitted.predict(replace(clean, rows=other))
    with pytest.raises(ValueError, match="different observable"):
        fit_temperature(
            pop,
            [raw],
            training=pops["training"],
            training_rows=fitted.admitted,
            plan=scope["plan"],
            calibrator_id="T",
            temperature_bounds=(0.5, 2),
            alignment="class_reweight",
        )
    clean.rows.loc[0, "market_excess"] += 0.01
    with pytest.raises(ValueError, match="changed"):
        fitted.predict(clean)


def test_calibration_is_invariant_to_disjoint_delivery_shards(example):
    scope, pops, batches = example
    full = pops["probability_calibration"]
    batch = batches[full.role]
    shards = []
    for part in (batch.path_ids[::2], batch.path_ids[1::2]):
        mask = batch.features.series_id.isin(part)
        shards.append(
            replace(
                batch,
                path_ids=part,
                features=batch.features.loc[mask],
                targets=batch.targets.loc[mask],
            )
        )
    split = prepare_population(
        shards[::-1],
        plan=scope["plan"],
        experiment=full.experiment,
        role=full.role,
        windows=scope["window"],
        weights=1.0,
    )
    assert split.population_id == full.population_id
    a = fit_classifier(
        pops["training"],
        predictors=("market_excess",),
        algorithm=LogisticClassifier(0.4),
        model_id="shard-A",
    )
    spec = dict(
        training=pops["training"],
        training_rows=a.admitted,
        plan=scope["plan"],
        calibrator_id="T",
        temperature_bounds=(0.3, 3.0),
        alignment="verify",
    )
    single = fit_temperature(full, [a.predict(full.signals()[0])], **spec)
    independent_batches = [a.predict(s) for s in reversed(split.signals())]
    multi = fit_temperature(split, independent_batches, **spec)
    assert multi.temperature == pytest.approx(single.temperature, abs=1e-8)
    assert multi.calibration_effective_prior == single.calibration_effective_prior


def test_calibration_only_publishes_named_mass_on_its_declared_support(example):
    scope, pops, _ = example
    pop = pops["probability_calibration"]
    model = fit_classifier(
        pops["training"],
        predictors=("market_excess",),
        algorithm=LogisticClassifier(1.0),
        model_id="test-probability",
    )
    raw = model.predict(pop.signals()[0])
    fit = fit_temperature(
        pop,
        [raw],
        training=pops["training"],
        training_rows=model.admitted,
        plan=scope["plan"],
        calibrator_id="T",
        temperature_bounds=(0.25, 3),
        alignment="verify",
    )
    calibrated = fit.apply(raw)
    adjusted = adjust_prior(
        calibrated,
        target_prior={"N": 1.0, "O": 0.0, "V": 0.0, "B": 0.0},
        target_prior_id="only-N",
    )
    with pytest.raises(ValueError, match="support"):
        replace(adjusted, rows=calibrated.rows)
    wrong_support = {"N": 0.0, "O": 0.25, "V": 0.25, "B": 0.5}
    with pytest.raises(ValueError, match="support"):
        replace(adjusted, calibration_effective_prior=wrong_support)
    foreign = raw.signals.rows.copy()
    foreign.attrs["dgp_version"] = "another-law"
    with pytest.raises(ValueError, match="transfer"):
        model.predict(replace(raw.signals, rows=foreign))


def test_decision_uses_correct_clock_and_constrains_only_at_economic_boundary():
    from hedging.strategy import hedge_instructions, revision_targets
    from hedging.models.api import Forecasts, forecast_grid
    from hedging.domain import TradingCalendar

    # At 101 the pre- and post-signal forecasts are 4 and 3 for target 107.
    # Constraining each forecast before differencing would incorrectly give 1.
    calendar = TradingCalendar([100, 101, 104, 107, 112])
    frame = pd.DataFrame([dict.fromkeys(FEATURE_COLUMNS, 1.0)] * 2)
    frame["beta_before"] = [-1.0, 1.25]
    s = Signals(
        frame.assign(series_id="stock", session=[100, 101]), calendar, "obs", "feat"
    )
    ex = Experiment("test", "plan", "law", "v", "feat", "weights")
    grid = forecast_grid(s)
    grid["beta_level"] = np.where(grid.horizon.eq(2), 3.0, 4.0)
    fc = Forecasts(s, ex, "hand", grid, {"training_population_id": "training"})
    instructions = hedge_instructions(
        fc, strategy_id="hand-band", hedge_id="SPY", band=0.2, limits=(-1.0, 1.0)
    )
    active = instructions.set_index("signal_session").loc[101]
    assert (
        active.execution_session,
        active.target_session,
        active.target_ratio,
        active.band,
    ) == (104, 107, 1, 0.2)
    revisions = revision_targets(fc, limits=(-1.0, 1.0)).set_index("signal_session")
    assert revisions.loc[100, "status"] == "missing_prior_forecast"
    assert revisions.loc[
        101, ["old_hedge", "prior_target", "target_ratio"]
    ].tolist() == [1.0, 107, 0.0]
    assert fc.rows.loc[fc.rows.horizon.eq(2), "beta_level"].tolist() == [3.0, 3.0]
