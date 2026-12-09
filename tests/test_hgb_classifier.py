"""Classifier handoff, weight-scale and migration equivalence oracles."""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from hedging.models.methods.state.classifier import fit_classifier
from hedging.models.methods.state.hgb import HGBClassifier
from test_model_estimators import _signals, _training

PARAMS = dict(
    max_leaf_nodes=7,
    max_iter=30,
    learning_rate=0.05,
    min_samples_leaf=10,
    l2_regularization=1.0,
    random_state=17,
    early_stopping=False,
)


def fixture():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(240, 3))
    y = np.tile(["V", "B", "N", "O"], 60)
    return x, y


def matrix(result, x, states):
    named = result.predict(x)
    assert set(named) == {"N", "O", "V", "B"}
    return np.column_stack([named[s] for s in states])


def test_equal_weights_exactly_reproduce_unweighted_fit_and_zero_rows_are_excluded():
    x, y = fixture()
    direct = HistGradientBoostingClassifier(**PARAMS).fit(x, y)
    model = HGBClassifier(**PARAMS)
    fitted = model.fit(x, y, sample_weight=np.full(len(y), 1 / len(y)))
    np.testing.assert_array_equal(
        matrix(fitted, x, direct.classes_), direct.predict_proba(x)
    )
    extended = model.fit(
        np.vstack([x, [1e300, np.nan, -1e300]]),
        np.concatenate([y, ["unused"]]),
        sample_weight=np.r_[np.ones(len(y)), 0],
    )
    np.testing.assert_array_equal(
        matrix(extended, x, direct.classes_), direct.predict_proba(x)
    )
    with pytest.raises(ValueError):
        fitted.predict(x[:, :2])


def test_nonuniform_normalization_and_named_output_do_not_follow_column_position(
    monkeypatch,
):
    recorded = {}

    class Spy:
        def __init__(self, **kwargs):
            recorded["parameters"] = kwargs

        def fit(self, x, y, **kwargs):
            recorded.update(x=x.copy(), y=y.copy(), **kwargs)
            self.classes_ = np.array(["V", "B", "N", "O"])
            self.n_features_in_ = x.shape[1]
            return self

        def predict_proba(self, x):
            return np.tile([0.1, 0.2, 0.3, 0.4], (len(x), 1))

    monkeypatch.setattr("sklearn.ensemble.HistGradientBoostingClassifier", Spy)
    x = np.arange(10).reshape(5, 2)
    labels = np.array(["unused", "N", "O", "V", "B"])
    model = HGBClassifier(**PARAMS)
    fitted = model.fit(x, labels, sample_weight=np.array([0, 2, 4, 2, 4.0]))
    np.testing.assert_array_equal(recorded["x"], x[1:])
    np.testing.assert_allclose(recorded["sample_weight"], [2 / 3, 4 / 3, 2 / 3, 4 / 3])
    assert recorded["parameters"] == PARAMS
    result = fitted.predict(x[:1])
    assert {k: v[0] for k, v in result.items()} == {
        "V": 0.1,
        "B": 0.2,
        "N": 0.3,
        "O": 0.4,
    }
    model.fit(x, labels, sample_weight=np.array([0, 2, 4, 2, 4.0]) * 1e200)
    np.testing.assert_allclose(recorded["sample_weight"], [2 / 3, 4 / 3, 2 / 3, 4 / 3])


def test_weighted_fit_invariant_to_global_mass_and_lifecycle_handoff():
    x, y = fixture()
    weights = np.tile([1.0, 2.0, 3.0, 4.0], 60)
    model = HGBClassifier(**PARAMS)
    a, b = (model.fit(x, y, sample_weight=weights * factor) for factor in (1, 32))
    np.testing.assert_array_equal(
        matrix(a, x, ["N", "O", "V", "B"]), matrix(b, x, ["N", "O", "V", "B"])
    )
    wrapped = fit_classifier(
        _training(),
        algorithm=replace(model, min_samples_leaf=1),
        predictors=["market_excess"],
        model_id="hgb-handoff/v1",
    )
    probabilities = wrapped.predict(_signals())
    assert (
        probabilities.stage == "raw"
        and probabilities.training_population_id == wrapped.training_population_id
    )
    np.testing.assert_allclose(probabilities.rows[["N", "O", "V", "B"]].sum(axis=1), 1)


def test_invalid_weights_support_data_and_underflow():
    x, y = fixture()
    model = HGBClassifier(**PARAMS)
    for weights in (
        np.zeros(len(y)),
        np.full(len(y), -1),
        np.full(len(y), np.inf),
        np.ones(len(y) - 1),
    ):
        with pytest.raises(ValueError):
            model.fit(x, y, sample_weight=weights)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=(y != "B").astype(float))
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        model.fit(bad, y, sample_weight=np.ones(len(y)))
    weights = np.ones(len(y))
    weights[:2] = [1e-300, 1e300]
    with pytest.raises(FloatingPointError):
        model.fit(x, y, sample_weight=weights)


@pytest.mark.parametrize(
    "change",
    [
        {"random_state": True},
        {"max_leaf_nodes": 1},
        {"max_iter": 0},
        {"min_samples_leaf": 1.5},
        {"learning_rate": np.nan},
        {"l2_regularization": -1},
        {"early_stopping": True},
    ],
)
def test_invalid_parameters(change):
    with pytest.raises(ValueError):
        HGBClassifier(**(PARAMS | change))
