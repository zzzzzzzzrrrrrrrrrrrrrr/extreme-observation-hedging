"""Behavioral, robustness and notebook-integration tests for GBDT and Huber candidates."""

from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

from hedging.domain import MECHANISMS, TradingCalendar
from hedging.features import FEATURE_COLUMNS
from hedging.models import Experiment, Signals
from hedging.models.combination import combine_forecasts
from hedging.models.methods.calibration import fit_temperature
from hedging.models.methods.conditional_beta import fit_experts
from hedging.models.methods.direct_beta import fit_direct
from hedging.models.methods.regressors.huber import HuberRegressor
from hedging.models.methods.regressors.ridge import RidgeRegressor
from hedging.models.methods.state import (
    GradientBoostingClassifier,
    LogisticClassifier,
    fit_classifier,
)
from hedging.models.prior_adjustment import adjust_prior
from hedging.models.training import prepare_population
from hedging.samples import SamplePlan, build_samples

SPEC = "nonlinear-robust-hand/v1"
TARGET_PRIOR = {"N": 0.4, "O": 0.3, "V": 0.2, "B": 0.1}


def _blank_features(keys: pd.DataFrame) -> pd.DataFrame:
    frame = keys.copy()
    for name in FEATURE_COLUMNS:
        frame[name] = False if name == "is_extreme" else 0.0
    return frame


def _quadrant_frames(*, role: str, family_prefix: str, repeats: int = 6):
    """Symmetric 2D quadrant task where marginal linear slopes vanish identically.

    Every class N/O/V/B has zero mean on both axes:
      - (+2, 0) and (-2, 0) -> N
      - (0, +2) and (0, -2) -> V
      - (+1, -1) and (-1, +1) -> O
      - (+1, +1) and (-1, -1) -> B
    Linear multinomial logit has zero gradient at slope=0 and predicts uniform 0.25.
    """
    clock = TradingCalendar([10, 20, 30, 40])
    templates = [
        ("N", 2.0, 0.0),
        ("N", -2.0, 0.0),
        ("V", 0.0, 2.0),
        ("V", 0.0, -2.0),
        ("O", 1.0, -1.0),
        ("O", -1.0, 1.0),
        ("B", 1.0, 1.0),
        ("B", -1.0, -1.0),
    ]
    rows_meta = []
    feature_map = {}
    series_id = 1000 if role == "training" else 5000
    for rep in range(repeats):
        fam = f"{family_prefix}-{rep}"
        for state, x1, x2 in templates:
            series_id += 1
            rows_meta.append(
                {
                    "series_id": series_id,
                    "mechanism": state,
                    "family_id": fam,
                    "first_session": 10,
                    "first_signal_session": 10,
                    "last_session": 40,
                    "generation_id": f"{family_prefix}-gen",
                    "dgp_id": "quadrant-hand",
                    "dgp_version": "v1",
                    "clock_id": clock.clock_id,
                    "innovation_group_id": fam,
                }
            )
            feature_map[series_id] = (x1, x2)

    paths = pd.DataFrame(rows_meta)
    keys = pd.MultiIndex.from_product(
        [paths.series_id.tolist(), clock.sessions], names=["series_id", "session"]
    ).to_frame(index=False)
    features = _blank_features(keys)
    features["beta_before"] = 1.0
    features["market_excess"] = features.series_id.map(
        {sid: vals[0] for sid, vals in feature_map.items()}
    )
    features["standardized_residual"] = features.series_id.map(
        {sid: vals[1] for sid, vals in feature_map.items()}
    )
    truth = keys.merge(paths[["series_id", "family_id", "mechanism"]], on="series_id")
    truth["true_beta"] = truth.mechanism.map({"N": 1.0, "O": 1.0, "V": 1.0, "B": 1.8})
    for frame in (features, truth):
        frame.attrs.update(
            generation_id=f"{family_prefix}-gen",
            dgp_id="quadrant-hand",
            dgp_version="v1",
        )
    features.attrs["feature_spec_id"] = SPEC
    return clock, paths, features, truth


def test_gbdt_separates_symmetric_interaction_where_linear_logit_is_blind():
    clock, train_paths, train_features, train_truth = _quadrant_frames(
        role="training", family_prefix="tr", repeats=6
    )
    _, cal_paths, cal_features, cal_truth = _quadrant_frames(
        role="probability_calibration", family_prefix="cal", repeats=4
    )
    all_paths = pd.concat([train_paths, cal_paths], ignore_index=True)
    splits = {
        **{f"tr-{i}": "training" for i in range(6)},
        **{f"cal-{i}": "probability_calibration" for i in range(4)},
    }
    joint_plan = SamplePlan(all_paths, family_splits=splits, calendars=[clock])
    experiment = Experiment(
        "quadrant-xor",
        joint_plan.plan_id,
        "quadrant-hand",
        "v1",
        SPEC,
        "uniform",
    )

    def build_pop(paths, features, truth, role):
        batch = build_samples(
            features[["series_id", "session", *FEATURE_COLUMNS]],
            truth,
            clock,
            reference=features,
            feature_columns=FEATURE_COLUMNS,
            plan=joint_plan,
            path_ids=paths.series_id,
            first_signal=10,
            last_signal=10,
            last_target=40,
        )
        return prepare_population(
            [batch],
            plan=joint_plan,
            experiment=experiment,
            windows=(10, 10, 40),
            role=role,
            weights=1.0,
            feature_columns=FEATURE_COLUMNS,
        )

    train_pop = build_pop(train_paths, train_features, train_truth, "training")
    cal_pop = build_pop(cal_paths, cal_features, cal_truth, "probability_calibration")

    predictors = ("market_excess", "standardized_residual")
    linear = fit_classifier(
        train_pop,
        algorithm=LogisticClassifier(regularization=1.0),
        predictors=predictors,
        model_id="linear-xor",
    )
    gbdt = fit_classifier(
        train_pop,
        algorithm=GradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.1,
            max_leaf_nodes=8,
            min_samples_leaf=2,
            l2_regularization=0.5,
            random_state=7,
        ),
        predictors=predictors,
        model_id="gbdt-xor",
    )

    # Order queries as [N, O, V, B] to match MECHANISMS along the diagonal.
    query_rows = _blank_features(
        pd.DataFrame({"series_id": [901, 902, 903, 904], "session": [10] * 4})
    )
    query_rows["beta_before"] = 1.0
    query_rows["market_excess"] = [2.0, 1.0, 0.0, 1.0]
    query_rows["standardized_residual"] = [0.0, -1.0, -2.0, 1.0]
    signals = Signals(
        query_rows, clock, "independent-queries", SPEC, feature_columns=FEATURE_COLUMNS
    )

    # Every class has zero mean on both axes, so linear logit predicts uniform 0.25.
    linear_probs = linear.predict(signals).rows[list(MECHANISMS)].to_numpy(dtype=float)
    np.testing.assert_allclose(linear_probs, np.full((4, 4), 0.25), atol=1e-7)

    gbdt_raw = gbdt.predict(signals)
    gbdt_probs = gbdt_raw.rows[list(MECHANISMS)].to_numpy(dtype=float)
    assert (gbdt_probs > 0).all()
    np.testing.assert_allclose(gbdt_probs.sum(axis=1), 1.0, atol=1e-12)
    assert np.diag(gbdt_probs).min() > 0.95

    # End-to-end temperature calibration, prior adjustment and expert combination.
    calibrator = fit_temperature(
        cal_pop,
        [gbdt.predict(s) for s in cal_pop.signals()],
        training=train_pop,
        training_rows=gbdt.admitted,
        plan=joint_plan,
        calibrator_id="gbdt-temp",
        temperature_bounds=(0.25, 4.0),
        alignment="class_reweight",
    )
    calibrated = calibrator.apply(gbdt_raw)
    assert calibrated.stage == "calibrated"
    adjusted = adjust_prior(
        calibrated, target_prior=TARGET_PRIOR, target_prior_id="hand-prior"
    )
    experts = fit_experts(
        train_pop,
        algorithm=HuberRegressor(regularization=0.5),
        predictors=predictors,
        model_id="huber-experts",
    )
    combined = combine_forecasts(
        adjusted, experts.predict(signals), method_id="gbdt-huber-combined"
    )
    h2 = combined.rows.loc[combined.rows.horizon.eq(2)].set_index("series_id")
    # Signal 904 is in the B quadrant (true_beta=1.8), while 902 is in O (true_beta=1.0).
    assert h2.loc[904, "beta_level"] > h2.loc[902, "beta_level"] + 0.5


def test_gbdt_preserves_weight_scale_invariance_prior_and_zero_weight_exclusion():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 2))
    y = np.array(list(MECHANISMS) * 10)
    weights = np.tile([1.0, 2.0, 3.0, 4.0], 10)
    algo = GradientBoostingClassifier(
        max_iter=30,
        learning_rate=0.08,
        max_leaf_nodes=5,
        max_depth=4,
        min_samples_leaf=3,
        l2_regularization=1.0,
        random_state=19,
    )
    fit_unit = algo.fit(x, y, sample_weight=weights)
    fit_scaled = algo.fit(x, y, sample_weight=weights * 250.0)
    fit_with_zero_outlier = algo.fit(
        np.vstack([x, [[1e8, -1e8]]]),
        np.append(y, "B"),
        sample_weight=np.append(weights, 0.0),
    )
    for state in MECHANISMS:
        np.testing.assert_allclose(
            fit_unit.predict(x)[state], fit_scaled.predict(x)[state], rtol=1e-12
        )
        np.testing.assert_allclose(
            fit_unit.predict(x)[state],
            fit_with_zero_outlier.predict(x)[state],
            rtol=1e-12,
        )

    # Constant predictor cannot split; predictions equal the weighted class prior.
    x_const = np.zeros((8, 1))
    y_const = np.array(["N", "N", "O", "O", "V", "V", "B", "B"])
    w_const = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    prior_fit = algo.fit(x_const, y_const, sample_weight=w_const)
    preds = prior_fit.predict(np.zeros((2, 1)))
    for state, expected_mass in {"N": 0.1, "O": 0.2, "V": 0.3, "B": 0.4}.items():
        np.testing.assert_allclose(
            preds[state], [expected_mass, expected_mass], atol=1e-7
        )


def test_huber_resists_severe_target_outlier_and_preserves_scaling_contracts():
    # Clean relation y = 1.0 + 2.0 * x on 20 points, plus one corrupted jump (+80).
    x_clean = np.linspace(-2.0, 2.0, 20).reshape(-1, 1)
    y_clean = 1.0 + 2.0 * x_clean.ravel()
    x_contaminated = np.vstack([x_clean, [[2.0]]])
    y_contaminated = np.append(y_clean, 85.0)
    weights = np.ones(len(y_contaminated))

    ridge = RidgeRegressor(regularization=0.05).fit(
        x_contaminated, y_contaminated, sample_weight=weights
    )
    huber = HuberRegressor(regularization=0.05, epsilon=1.35).fit(
        x_contaminated, y_contaminated, sample_weight=weights
    )
    probe = np.array([[-1.5], [0.0], [1.5]])
    true_target = 1.0 + 2.0 * probe.ravel()

    huber_err = np.max(np.abs(huber.predict(probe) - true_target))
    ridge_err = np.max(np.abs(ridge.predict(probe) - true_target))
    assert huber_err < 0.25
    assert ridge_err > 4.0

    # Weight scale invariance and zero-weight outlier exclusion (in both X and y).
    huber_rescaled = HuberRegressor(regularization=0.05, epsilon=1.35).fit(
        x_contaminated, y_contaminated, sample_weight=weights * 500.0
    )
    huber_zero_row = HuberRegressor(regularization=0.05, epsilon=1.35).fit(
        np.vstack([x_contaminated, [[1e7]]]),
        np.append(y_contaminated, -1e7),
        sample_weight=np.append(weights, 0.0),
    )
    # Inference batch [1.0, 17.0] would expose any accidental test-time restandardization.
    test_batch = np.array([[1.0], [17.0]])
    np.testing.assert_allclose(
        huber.predict(test_batch), huber_rescaled.predict(test_batch), rtol=1e-8
    )
    np.testing.assert_allclose(
        huber.predict(test_batch), huber_zero_row.predict(test_batch), rtol=1e-8
    )

    # Exact constant-target recovery and dimension validation.
    const_fit = HuberRegressor(regularization=1.0).fit(
        np.array([[-1.0, 2.0], [3.0, -4.0]]),
        np.array([2.75, 2.75]),
        sample_weight=np.array([1.0, 3.0]),
    )
    np.testing.assert_allclose(const_fit.predict(np.array([[10.0, -20.0]])), [2.75])
    with pytest.raises(ValueError, match="columns"):
        const_fit.predict(np.array([[10.0]]))


def test_huber_integrates_with_fit_experts_and_fit_direct():
    clock, paths, features, truth = _quadrant_frames(
        role="training", family_prefix="hub", repeats=3
    )
    plan = SamplePlan(
        paths,
        family_splits={f"hub-{i}": "training" for i in range(3)},
        calendars=[clock],
    )
    samples = build_samples(
        features[["series_id", "session", *FEATURE_COLUMNS]],
        truth,
        clock,
        reference=features,
        feature_columns=FEATURE_COLUMNS,
        plan=plan,
        first_signal=10,
        last_signal=10,
        last_target=40,
    )
    experiment = Experiment(
        "huber-integration", plan.plan_id, "quadrant-hand", "v1", SPEC, "uniform"
    )
    population = prepare_population(
        [samples],
        plan=plan,
        experiment=experiment,
        windows=(10, 10, 40),
        role="training",
        weights=1.0,
        feature_columns=FEATURE_COLUMNS,
    )
    experts = fit_experts(
        population,
        algorithm=HuberRegressor(regularization=0.5),
        predictors=("market_excess", "standardized_residual"),
        model_id="huber-B",
    )
    direct = fit_direct(
        population,
        algorithm=HuberRegressor(regularization=0.5),
        predictors=("market_excess", "standardized_residual"),
        model_id="huber-direct",
        target_prior=TARGET_PRIOR,
        target_prior_id="hand-prior",
    )
    query_rows = _blank_features(pd.DataFrame({"series_id": [701], "session": [10]}))
    query_rows["beta_before"] = 2.5
    signals = Signals(
        query_rows, clock, "anchor-check", SPEC, feature_columns=FEATURE_COLUMNS
    )
    # Training anchor was 1.0, true_beta={N:1.0, O:1.0, V:1.0, B:1.8} -> corrections {0,0,0,0.8}.
    # At new signal anchor 2.5, reconstructed expert levels must be [2.5, 2.5, 2.5, 3.3].
    expert_out = experts.predict(signals).rows
    for h in (2, 3):
        row = expert_out.loc[expert_out.horizon.eq(h), list(MECHANISMS)].to_numpy(
            dtype=float
        )
        np.testing.assert_allclose(row, [[2.5, 2.5, 2.5, 3.3]], atol=1e-7)
    direct_out = direct.predict(signals).rows
    # Target prior puts 0.1 mass on B (1.8) and 0.9 on 1.0 -> weighted Huber level between 1.0 and 1.8.
    assert direct_out.status.eq("available").all()
    assert direct_out.beta_level.between(0.99, 1.81).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": 0},
        {"max_iter": True},
        {"learning_rate": 0.0},
        {"learning_rate": 1.5},
        {"learning_rate": False},
        {"max_leaf_nodes": 1},
        {"max_leaf_nodes": True},
        {"max_depth": 0},
        {"min_samples_leaf": 0},
        {"l2_regularization": -0.1},
        {"l2_regularization": np.nan},
        {"random_state": True},
        {"random_state": 1.5},  # type: ignore[arg-type]
    ],
)
def test_gbdt_rejects_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        GradientBoostingClassifier(**kwargs)


@pytest.mark.parametrize(
    ("reg", "kwargs"),
    [
        (0.0, {}),
        (-1.0, {}),
        (True, {}),
        (1.0, {"epsilon": 1.0}),
        (1.0, {"epsilon": 0.9}),
        (1.0, {"epsilon": True}),
        (1.0, {"max_iter": 0}),
        (1.0, {"max_iter": False}),
        (1.0, {"tol": 0.0}),
        (1.0, {"tol": np.inf}),
    ],
)
def test_huber_rejects_invalid_hyperparameters(reg, kwargs):
    with pytest.raises(ValueError):
        HuberRegressor(reg, **kwargs)


def test_comparative_notebook_executes_cleanly_end_to_end(tmp_path):
    notebook = (
        Path(__file__).resolve().parents[1]
        / "notebooks"
        / "nonlinear-robust-models.ipynb"
    )
    parsed = nbformat.read(notebook, as_version=4)
    assert not any(
        cell.get("outputs") or cell.get("attachments") for cell in parsed.cells
    )
    scope: dict = {}
    code_cells = [cell.source for cell in parsed.cells if cell.cell_type == "code"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MPLBACKEND", "Agg")
        patch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
        for cell in code_cells:
            exec(compile(cell, str(notebook), "exec"), scope)
        scope["plt"].close("all")

    expected_methods = {
        "logistic-ridge",
        "gbdt-ridge",
        "logistic-huber",
        "gbdt-huber",
        "direct-ridge",
        "direct-huber",
        "reference",
    }
    assert set(scope["beta_evaluation"].summary.method) == expected_methods
    assert set(scope["expected_eval"].split) == {"final_evaluation"}
    assert scope["experiment_a"].summary.paired_events.gt(0).all()
    accounts = scope["accounts"]
    assert len(accounts) == len(expected_methods) * 2
    for days in accounts.values():
        np.testing.assert_allclose(
            days.equity - days.beginning_equity, days.net_pnl, atol=1e-11
        )
    assert (
        scope["paired_diff_interval"].finite_draws
        == scope["paired_diff_interval"].draws
    )
