"""Analytic optima and eligibility counterexamples for the M3 baselines."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest

from hedging.domain import MECHANISMS
from hedging.models.api import Experiment, Signals
from hedging.models.methods.state import fit_classifier
from hedging.models.methods.state import GaussianNaiveBayes, LogisticClassifier
from hedging.models.methods.regressors.ridge import RidgeRegressor
from hedging.models.methods.direct_beta import fit_direct
from hedging.models.methods.conditional_beta import fit_experts
from hedging.models.training import prepare_population
from hedging.domain import TradingCalendar
from hedging.features import FEATURE_COLUMNS
from hedging.samples import SamplePlan, build_samples


# Each state has one minus and one plus observation for a ridge slope oracle.
IDS = [61, 12, 31, 22, 96, 77, 49, 30]
STATES = ["N", "N", "O", "O", "V", "V", "B", "B"]
TARGET = {"B": 0.1, "V": 0.2, "O": 0.3, "N": 0.4}
SPEC = "hand-observables/v1"


def _features(keys):
    frame = keys.copy()
    for name in FEATURE_COLUMNS:
        frame[name] = False if name == "is_extreme" else 0.0
    return frame


def _training(
    *,
    missing_three=(30,),
    missing_anchor=(),
    weights=1.0,
    extra_feature=None,
    separate_anchor=False,
):
    """One signal per path, with independent t+2 and t+3 labels on an irregular clock."""
    clock = TradingCalendar([10, 20, 31, 55])
    keys = pd.MultiIndex.from_product(
        [IDS, clock.sessions], names=["series_id", "session"]
    ).to_frame(index=False)
    paths = pd.DataFrame(
        {
            "series_id": IDS,
            "mechanism": STATES,
            "family_id": ["left", "right"] * 4,
            "first_session": 10,
            "first_signal_session": 10,
            "last_session": 55,
            "generation_id": "hand-generation",
            "dgp_id": "hand",
            "dgp_version": "v1",
            "clock_id": clock.clock_id,
            "innovation_group_id": ["left", "right"] * 4,
        }
    )
    plan = SamplePlan(
        paths,
        family_splits={"left": "training", "right": "training"},
        calendars=[clock],
    )
    features = _features(keys)
    features["beta_before"] = 3.0
    features.loc[features.series_id.isin(missing_anchor), "beta_before"] = np.nan
    # These two observables give distinct regression and classification hand cases.
    sign = features.series_id.map(dict(zip(IDS, [-1.0, 1.0] * 4, strict=True)))
    features["market_residual_product"] = sign
    features["market_excess"] = features.series_id.map(
        dict(zip(IDS, [-1.0] * 4 + [1.0] * 4, strict=True))
    )
    feature_columns = FEATURE_COLUMNS
    specification = SPEC
    if extra_feature is not None:
        features[extra_feature] = features.market_excess
        feature_columns = (*FEATURE_COLUMNS, extra_feature)
        specification += "/extended"
    if separate_anchor:
        feature_columns = tuple(
            name for name in feature_columns if name != "beta_before"
        )
        specification += "/separate-reference"
    truth = keys.merge(paths[["series_id", "family_id", "mechanism"]], on="series_id")
    intercept = truth.mechanism.map({"N": 0.0, "O": 2.0, "V": 4.0, "B": 6.0})
    truth["true_beta"] = np.where(
        truth.session.eq(31), intercept + 2 * sign, intercept + 2.0
    )
    truth.loc[
        truth.series_id.isin(missing_three) & truth.session.eq(55), "true_beta"
    ] = np.nan
    for frame in (features, truth):
        frame.attrs.update(
            generation_id="hand-generation", dgp_id="hand", dgp_version="v1"
        )
    features.attrs["feature_spec_id"] = specification
    samples = build_samples(
        features[["series_id", "session", *feature_columns]],
        truth,
        clock,
        reference=features,
        feature_columns=feature_columns,
        plan=plan,
        first_signal=10,
        last_signal=10,
        last_target=55,
    )
    experiment = Experiment(
        "weighted-hand-fit", plan.plan_id, "hand", "v1", specification, "hand-weights"
    )
    if isinstance(weights, list):
        weights = pd.Series(
            weights,
            index=pd.MultiIndex.from_arrays(
                [IDS, [10] * len(IDS)], names=["series_id", "session"]
            ),
        )
    return prepare_population(
        [samples],
        plan=plan,
        experiment=experiment,
        windows=(10, 10, 55),
        role="training",
        weights=weights,
        feature_columns=feature_columns,
    )


def _signals(
    *, excess=(-1.0, 1.0), anchor=(7.0, 7.0), sessions=(10, 10), extra_feature=None
):
    rows = _features(
        pd.DataFrame({"series_id": range(101, 101 + len(excess)), "session": sessions})
    )
    rows["market_excess"] = excess
    rows["market_residual_product"] = list(excess)
    rows["beta_before"] = anchor
    feature_columns = FEATURE_COLUMNS
    specification = SPEC
    if extra_feature is not None:
        rows[extra_feature] = rows.market_excess
        feature_columns = (*FEATURE_COLUMNS, extra_feature)
        specification += "/extended"
    return Signals(
        rows,
        TradingCalendar([10, 20, 31, 55]),
        "independent-observations",
        specification,
        feature_columns=feature_columns,
    )


def _direct(population, predictors=("market_volatility",), target=TARGET):
    return fit_direct(
        population,
        predictors=predictors,
        algorithm=RidgeRegressor(1.0),
        model_id="direct-test",
        target_prior=target,
        target_prior_id="target-test",
    )


def test_multinomial_logit_matches_nonconstant_analytic_regularized_solution():
    # At x=+1 half the labels are V and half B. Symmetry gives slopes [-a,-a,a,a].
    # At a=log(3)/2 these probabilities make the high-class score gradient -1/8.
    # Adding lambda*a cancels it exactly when lambda=1/(4*log(3)).
    model = fit_classifier(
        _training(),
        predictors=["market_excess"],
        algorithm=LogisticClassifier(1 / (4 * np.log(3))),
        model_id="four-way",
    )
    result = model.predict(_signals())
    np.testing.assert_allclose(
        result.rows[list(MECHANISMS)],
        [
            [0.375, 0.375, 0.125, 0.125],
            [0.125, 0.125, 0.375, 0.375],
        ],
        atol=1e-7,
    )
    # All eight signals are quiet; the unavailable t+3 label is irrelevant to A.
    assert len(model.admitted) == 8 and model.training_prior == dict.fromkeys(
        MECHANISMS, 0.25
    )
    assert result.stage == "raw"


def test_classifier_prior_and_raw_intercept_follow_effective_loss_weights():
    model = fit_classifier(
        _training(weights=[1, 1, 2, 2, 3, 3, 4, 4]),
        predictors=["market_volatility"],
        algorithm=LogisticClassifier(2.0),
        model_id="intercept-only",
    )
    expected = {"N": 0.1, "O": 0.2, "V": 0.3, "B": 0.4}
    assert model.training_prior == pytest.approx(expected)
    raw = model.predict(_signals()).rows
    for state, mass in expected.items():
        np.testing.assert_allclose(raw[state], mass, atol=1e-7)


def test_experts_reconstruct_at_signal_anchor_and_direct_retains_horizon_specific_priors():
    data = _training(weights=[1, 1, 2, 2, 3, 3, 4, 4])
    experts = fit_experts(
        data,
        predictors=["market_volatility"],
        algorithm=RidgeRegressor(1),
        model_id="eight-heads",
    )
    direct = _direct(data)
    signals = _signals()
    out = experts.predict(signals).rows.set_index(["horizon", "series_id"])
    for horizon, target_date, expected in [
        (2, 31, [4, 6, 8, 10]),
        (3, 55, [6, 8, 10, 12]),
    ]:
        # Training anchor was 3. The published levels use the new signal anchor 7.
        row = out.loc[horizon, 101]
        assert row.target_session == target_date
        np.testing.assert_allclose(row[list(MECHANISMS)].astype(float), expected)
    assert direct.base_priors[2] == pytest.approx(
        {"N": 0.1, "O": 0.2, "V": 0.3, "B": 0.4}
    )
    assert direct.base_priors[3] == pytest.approx(
        {"N": 2 / 16, "O": 4 / 16, "V": 6 / 16, "B": 4 / 16}
    )
    assert set(direct.admitted[2].series_id) - set(direct.admitted[3].series_id) == {30}
    mass = direct.admitted[3].groupby("mechanism").effective_weight.sum()
    assert (mass / mass.sum()).to_dict() == pytest.approx(TARGET)
    # Direct learns levels. The target-weighted class means are 2 and 4.
    direct_rows = direct.predict(signals).rows
    np.testing.assert_allclose(
        direct_rows.beta_level, np.where(direct_rows.horizon == 2, 2.0, 4.0)
    )


def test_ridge_penalty_uses_mean_loss_and_training_only_standardization():
    # Each class has x=-1 and +1 with equal within-class weights; E[x]=0, E[x²]=1.
    # In y=a_state+2x and lambda=1 the ridge slope is 2/(1+1)=1.
    # One inference batch has only x=1 and 17, so refitting its scaler would be visible.
    signals = _signals(excess=(1.0, 17.0))
    for scale in (1.0, 100.0):
        data = _training(weights=scale)
        direct = _direct(data, predictors=["market_residual_product"])
        rows = direct.predict(signals).rows
        np.testing.assert_allclose(rows[rows.horizon == 2].beta_level, [3, 19])


def test_no_supported_horizon_expert_and_zero_target_mass():
    data = _training(missing_three=(30, 49))
    model = fit_experts(
        data,
        predictors=["market_volatility"],
        algorithm=RidgeRegressor(1),
        model_id="partial",
    )
    rows = model.predict(_signals()).rows
    assert rows.loc[rows.horizon.eq(3), "B"].isna().all()
    assert rows.loc[rows.horizon.eq(3), ["N", "O", "V"]].notna().all().all()
    with pytest.raises(ValueError, match="Horizon 3 lacks support"):
        _direct(data)
    direct = _direct(data, target={"N": 1, "O": 0, "V": 0, "B": 0})
    assert direct.predict(_signals()).rows.beta_level.tolist() == pytest.approx(
        [0, 0, 2, 2]
    )


def test_level_head_retains_available_labels_when_reference_is_unselected_and_missing():
    # Neither B path has a reference. Its two-day labels both exist; one three-day
    # label exists. Those labels support a direct level fit but no B correction.
    data = _training(missing_anchor=(30, 49), weights=[1, 1, 2, 2, 3, 3, 4, 4])
    level = _direct(data)
    assert level.base_priors[2]["B"] == pytest.approx(8 / 20)
    assert level.base_priors[3]["B"] == pytest.approx(4 / 16)
    signals = _signals(anchor=(np.nan, np.nan))
    np.testing.assert_allclose(level.predict(signals).rows.beta_level, [2, 2, 4, 4])
    expert = fit_experts(
        data,
        predictors=["market_volatility"],
        algorithm=RidgeRegressor(1),
        model_id="B",
    )
    assert expert.admitted[(2, "B")].empty and expert.admitted[(3, "B")].empty
    assert expert.predict(signals).rows.status.eq("missing_reference").all()
    # Selecting beta_before as a direct predictor again requires it at inference.
    anchored = _direct(_training(), predictors=["beta_before"])
    assert anchored.predict(signals).rows.status.eq("missing_features").all()


def test_reference_anchor_is_independent_of_the_predictor_schema():
    data = _training(separate_anchor=True)
    assert "beta_before" not in data.feature_columns
    assert data.reference_beta.eq(3).all()
    signals = replace(
        _signals(),
        feature_columns=data.feature_columns,
        feature_spec_id=data.experiment.feature_spec_id,
    )
    without_anchor = replace(signals, rows=signals.rows.drop(columns="beta_before"))
    classifier = fit_classifier(
        data,
        algorithm=LogisticClassifier(1),
        predictors=("market_excess",),
        model_id="separate-reference-A",
    )
    for model in (classifier, _direct(data)):
        pd.testing.assert_frame_equal(
            model.predict(signals).rows, model.predict(without_anchor).rows
        )
    experts = fit_experts(
        data,
        algorithm=RidgeRegressor(1),
        predictors=("market_excess",),
        model_id="separate-reference-B",
    )
    shifted = replace(signals, rows=signals.rows.assign(beta_before=9.0))
    np.testing.assert_allclose(
        experts.predict(shifted).rows[list(MECHANISMS)],
        experts.predict(signals).rows[list(MECHANISMS)] + 2.0,
    )
    assert all(audit.beta_before.eq(3).all() for audit in experts.admitted.values())
    with pytest.raises(ValueError, match="explicit reference beta anchor"):
        experts.predict(without_anchor)


def test_missing_signals_keep_the_economic_keys_and_both_horizons():
    data = _training()
    signals = _signals(
        excess=(np.nan, 1.0, 1.0), anchor=(7.0, np.nan, 3.0), sessions=(10, 10, 55)
    )
    classifier = fit_classifier(
        data,
        predictors=["market_excess"],
        algorithm=LogisticClassifier(1),
        model_id="A",
    )
    raw = classifier.predict(signals).rows
    assert raw.status.tolist() == ["missing_features", "available", "available"]
    assert raw.loc[0, list(MECHANISMS)].isna().all()
    for model, missing_anchor_status in (
        (
            fit_experts(
                data,
                predictors=["market_excess"],
                algorithm=RidgeRegressor(1),
                model_id="B",
            ),
            "missing_reference",
        ),
        (_direct(data, predictors=["market_excess"]), "available"),
    ):
        rows = model.predict(signals).rows
        assert len(rows) == 6
        assert rows.groupby("series_id").status.unique().map(list).to_dict() == {
            101: ["missing_features"],
            102: [missing_anchor_status],
            103: ["outside_clock"],
        }


def test_fitting_rejects_held_out_roles_before_reading_labels():
    population = _training()
    for role in ("tuning", "probability_calibration", "final_evaluation"):
        blocked = replace(population, role=role, targets=None)
        for fit, algorithm in (
            (fit_classifier, LogisticClassifier(1)),
            (fit_experts, RidgeRegressor(1)),
            (_direct, None),
        ):
            with pytest.raises(ValueError, match="training role"):
                if fit is _direct:
                    fit(blocked)
                else:
                    fit(
                        blocked,
                        predictors=["market_excess"],
                        algorithm=algorithm,
                        model_id="bad-role",
                    )


def test_later_fits_reject_in_place_change_to_frozen_training_weights():
    data = _training()
    model = fit_classifier(
        data,
        predictors=["market_excess"],
        algorithm=LogisticClassifier(1),
        model_id="A",
    )
    assert model.admitted.effective_weight.sum() == 8
    data.weights.iloc[0] = 9.0
    # Without a fresh integrity check, B would accept mass 16 and label that
    # population with exactly the same ID as the classifier's mass-8 fit.
    with pytest.raises(ValueError):
        fit_experts(
            data,
            predictors=["market_excess"],
            algorithm=RidgeRegressor(1),
            model_id="B",
        )


def test_explicit_feature_extension_reaches_all_fitters_without_shared_algorithm_changes():
    # This new observable is an alternate name for the known hand-case x.
    # The same independent logit/ridge solutions must hold through a new schema.
    name = "observable_extension"
    data = _training(extra_feature=name)
    signals = _signals(extra_feature=name)
    classifier = fit_classifier(
        data,
        predictors=[name],
        algorithm=LogisticClassifier(1 / (4 * np.log(3))),
        model_id="new-A",
    )
    experts = fit_experts(
        data, predictors=[name], algorithm=RidgeRegressor(1), model_id="new-B"
    )
    direct = _direct(data, predictors=[name], target=dict.fromkeys(MECHANISMS, 0.25))
    np.testing.assert_allclose(
        classifier.predict(signals).rows[list(MECHANISMS)],
        [[0.375, 0.375, 0.125, 0.125], [0.125, 0.125, 0.375, 0.375]],
        atol=1e-7,
    )
    expert_rows = experts.predict(signals).rows
    np.testing.assert_allclose(
        expert_rows.loc[expert_rows.horizon.eq(2), list(MECHANISMS)],
        [[4, 6, 8, 10], [4, 6, 8, 10]],
    )
    rows = direct.predict(signals).rows
    # Equal class masses give E[x]=0, E[y]=3, Cov(x,y)=2; ridge slope=1.
    np.testing.assert_allclose(rows.loc[rows.horizon.eq(2), "beta_level"], [2, 4])
    same_version_wrong_schema = replace(
        signals, rows=signals.rows.drop(columns=name), feature_columns=FEATURE_COLUMNS
    )
    for model in (classifier, experts, direct):
        with pytest.raises(ValueError, match="schema"):
            model.predict(same_version_wrong_schema)
    changed_order = replace(signals, feature_columns=signals.feature_columns[::-1])
    assert changed_order.identity != signals.identity
    with pytest.raises(ValueError, match="schema"):
        classifier.predict(changed_order)
    data.features.loc[0, name] = 99
    with pytest.raises(ValueError, match="changed"):
        data.verify()


@dataclass(frozen=True)
class _ConstantPrediction:
    value: float

    def predict(self, x):
        return np.full(len(x), self.value)


@dataclass(frozen=True)
class _WeightedMean:
    offset: float = 0.0

    def fit(self, x, y, *, sample_weight):
        return _ConstantPrediction(
            float(np.average(y, weights=sample_weight)) + self.offset
        )


def test_regressors_replace_individual_state_horizons_and_direct_heads():
    data = _training(weights=[1, 3, 2, 2, 3, 3, 4, 0])
    signals = _signals()
    choices = {
        (horizon, state): RidgeRegressor(1)
        for horizon in (2, 3)
        for state in MECHANISMS
    }
    choices[(2, "B")] = _WeightedMean(11)
    choices[(3, "N")] = _WeightedMean(-2)
    experts = fit_experts(
        data, algorithm=choices, predictors=("market_volatility",), model_id="mixed-B"
    )
    rows = experts.predict(signals).rows
    np.testing.assert_allclose(
        rows.loc[rows.horizon.eq(2), list(MECHANISMS)], [[5, 6, 8, 19]] * 2
    )
    np.testing.assert_allclose(
        rows.loc[rows.horizon.eq(3), list(MECHANISMS)], [[4, 8, 10, 12]] * 2
    )
    assert experts.admitted[(2, "B")].effective_weight.tolist() == [0, 4]
    direct = fit_direct(
        data,
        algorithm={2: _WeightedMean(0.5), 3: RidgeRegressor(1)},
        predictors=("market_volatility",),
        model_id="mixed-direct",
        target_prior=TARGET,
        target_prior_id="hand-target",
    )
    direct_rows = direct.predict(signals).rows
    # Horizon 2 weighted state means are 1,2,4,4. The target mean is 2.2.
    np.testing.assert_allclose(direct_rows.beta_level, [2.7, 2.7, 4, 4])
    assert direct.admitted[2].groupby("mechanism").effective_weight.sum().to_dict() == (
        pytest.approx(TARGET)
    )
    with pytest.raises(ValueError, match="each state and horizon"):
        fit_experts(
            data,
            algorithm={(2, "B"): _WeightedMean()},
            predictors=("market_volatility",),
            model_id="incomplete-B",
        )
    with pytest.raises(ValueError, match="each horizon"):
        fit_direct(
            data,
            algorithm={2: _WeightedMean()},
            predictors=("market_volatility",),
            model_id="incomplete-direct",
            target_prior=TARGET,
            target_prior_id="hand-target",
        )


def test_gaussian_classifier_preserves_weighted_law_and_ignores_zero_weight_extremes():
    # Both members of each class have identical, informative x. The Gaussian
    # variance floor is .25*Var(x)=.25; odds for wrong-group classes are exp(-8).
    config = GaussianNaiveBayes(var_smoothing=0.25)
    expected_prior = {"N": 0.1, "O": 0.2, "V": 0.3, "B": 0.4}
    fitted = fit_classifier(
        _training(weights=[1, 1, 2, 2, 3, 3, 4, 4]),
        algorithm=config,
        predictors=("market_excess",),
        model_id="weighted-NB",
    )
    raw = fitted.predict(_signals()).rows
    expected = np.array(
        [
            [0.1, 0.2, 0.3 * np.exp(-8), 0.4 * np.exp(-8)],
            [0.1 * np.exp(-8), 0.2 * np.exp(-8), 0.3, 0.4],
        ]
    )
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(raw[list(MECHANISMS)], expected, rtol=1e-12)
    assert fitted.training_prior == pytest.approx(expected_prior)
    # An excluded outlier must not enter GaussianNB's unweighted smoothing variance.
    x = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    labels = np.array(MECHANISMS)
    first = config.fit(x, labels, sample_weight=np.ones(4))
    with_outlier = config.fit(
        np.concatenate((x, [[1e6]])),
        np.concatenate((labels, ["N"])),
        sample_weight=np.array([100, 100, 100, 100, 0]),
    )
    for state in MECHANISMS:
        np.testing.assert_allclose(
            first.predict(x)[state], with_outlier.predict(x)[state]
        )
