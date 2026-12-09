"""Synthetic contract checks derived from named classes and effective weights."""

from dataclasses import replace

import numpy as np
import pytest

from hedging.domain import MECHANISMS
from hedging.models.methods.state.mlp import MLPClassifier
from hedging.models.methods.state.random_forest import RandomForestClassifier
from hedging.models.methods.state.rbf import RBFClassifier


ALGORITHMS = [
    RBFClassifier(gamma=0.5, C=20, n_components=12, random_state=19),
    MLPClassifier(
        hidden_layer_sizes=(8,),
        alpha=0.01,
        learning_rate_init=0.03,
        batch_size=24,
        max_epochs=60,
        random_state=19,
        checkpoint_every=10,
    ),
    RandomForestClassifier(
        n_estimators=9,
        min_samples_leaf=1,
        max_features=1.0,
        random_state=19,
        bootstrap=False,
    ),
]


def training_data():
    # Deliberately differ from both lexical and domain ordering.
    centers = np.array([[-2, -2], [2, 2], [-2, 2], [2, -2]], dtype=float)
    labels = np.array(["V", "N", "B", "O"])
    noise = np.random.default_rng(23).normal(scale=0.1, size=(24, 2))
    return np.repeat(centers, 6, axis=0) + noise, np.repeat(labels, 6)


def probabilities(fitted, x):
    named = fitted.predict(x)
    assert set(named) == set(MECHANISMS)
    return np.column_stack([named[state] for state in MECHANISMS])


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_named_probabilities_are_learned_at_any_feature_width(algorithm):
    x, y = training_data()
    fitted = algorithm.fit(x, y, sample_weight=np.ones(len(x)))
    values = probabilities(fitted, x)
    assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(values.sum(axis=1), 1)
    # A class-order permutation would violate the independent cluster oracle.
    np.testing.assert_array_equal(np.asarray(MECHANISMS)[values.argmax(axis=1)], y)
    np.testing.assert_allclose(values[:3], probabilities(fitted, x[:3]))
    assert probabilities(fitted, np.empty((0, 2))).shape == (0, 4)
    with pytest.raises(ValueError, match="fitted width"):
        fitted.predict(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="finite observables"):
        fitted.predict(np.full((1, 2), np.nan))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_zero_weight_rows_have_no_influence_and_global_weight_scale_is_irrelevant(
    algorithm,
):
    x, y = training_data()
    weights = np.arange(1, len(x) + 1, dtype=float)
    expected = probabilities(algorithm.fit(x, y, sample_weight=weights), x)
    extended = algorithm.fit(
        np.vstack([x, [np.nan, np.inf]]),
        np.append(y, "unknown"),
        sample_weight=np.append(weights * 100, 0),
    )
    np.testing.assert_allclose(probabilities(extended, x), expected, atol=1e-12)
    repeated = algorithm.fit(x, y, sample_weight=weights)
    np.testing.assert_allclose(probabilities(repeated, x), expected, atol=1e-12)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_unequal_class_weights_change_predictions(algorithm):
    # Identical observables force class frequencies, rather than features, to
    # explain a different B probability. Forest has a single unsplittable leaf.
    _, y = training_data()
    x = np.zeros((len(y), 2))
    uniform = algorithm.fit(x, y, sample_weight=np.ones(len(y))).predict(x)["B"]
    weights = np.where(y == "B", 8.0, 1.0)
    weighted = algorithm.fit(x, y, sample_weight=weights).predict(x)["B"]
    assert np.all(weighted > uniform + 0.1)
    if not isinstance(algorithm, MLPClassifier):
        np.testing.assert_allclose(weighted, 8 / 11, atol=1e-5)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_each_named_class_needs_positive_training_support(algorithm):
    x, y = training_data()
    with pytest.raises(ValueError, match="all named N/O/V/B"):
        algorithm.fit(x, y, sample_weight=(y != "B").astype(float))
    with pytest.raises(ValueError, match="all named N/O/V/B"):
        algorithm.fit(x, y, sample_weight=np.zeros(len(y)))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        algorithm.fit(x, y, sample_weight=-np.ones(len(y)))
    with pytest.raises(ValueError, match="aligned"):
        algorithm.fit(x, y[:-1], sample_weight=np.ones(len(y)))


@pytest.mark.parametrize("algorithm", ALGORITHMS[:2])
def test_fitted_scaling_is_training_only(algorithm):
    x, y = training_data()
    weights = np.arange(1, len(x) + 1, dtype=float)
    center = np.average(x, axis=0, weights=weights)
    spread = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights))
    fitted = algorithm.fit(x, y, sample_weight=weights)
    standardized = algorithm.fit((x - center) / spread, y, sample_weight=weights)
    query = np.array([[0.0, 0.0], [0.5, -0.5]])
    expected = probabilities(standardized, (query - center) / spread)
    np.testing.assert_allclose(probabilities(fitted, query), expected, atol=1e-10)
    # An unrelated extreme inference row must not refit the training transform.
    joint = probabilities(fitted, np.vstack([query, [10000, -10000]]))
    np.testing.assert_allclose(joint[:2], expected, atol=1e-10)


def test_mlp_checkpoints_keep_earliest_tie_and_never_train_on_tuning_data():
    x, y = training_data()
    algorithm = replace(ALGORITHMS[1], max_epochs=5, checkpoint_every=2)
    snapshots = []

    def checkpoint(record, predictor, improved):
        snapshots.append((record, predictor, improved))

    # Repeated observables give a mathematically exact 0.5 AUC at every epoch.
    tune_x = np.full((2, 2), 1000.0)
    fitted = algorithm.fit_with_checkpoints(
        x,
        y,
        sample_weight=np.ones(len(x)),
        tune_x=tune_x,
        tune_y=np.array(["B", "N"]),
        checkpoint=checkpoint,
    )
    assert [record.epoch for record, _, _ in snapshots] == [2, 4, 5]
    assert [improved for _, _, improved in snapshots] == [True, False, False]
    assert fitted.best_epoch == 2 and fitted.best_model_tune_nb_auc == 0.5
    second_epoch = replace(algorithm, max_epochs=2).fit(
        x, y, sample_weight=np.ones(len(x))
    )
    np.testing.assert_allclose(probabilities(fitted, x), probabilities(second_epoch, x))
    for record, predictor, _ in snapshots:
        assert record.samples_seen == record.epoch * len(x)
        np.testing.assert_allclose(
            probabilities(predictor, x), probabilities(fitted, x)
        )
    assert len(fitted.history) == 3
    with pytest.raises(ValueError, match="both B and N"):
        algorithm.fit_with_checkpoints(
            x,
            y,
            sample_weight=np.ones(len(x)),
            tune_x=tune_x,
            tune_y=np.array(["B", "O"]),
        )


def test_rbf_rejects_silent_component_budget_reduction():
    x, y = training_data()
    algorithm = replace(ALGORITHMS[0], n_components=len(x) + 1)
    with pytest.raises(ValueError, match="components exceed"):
        algorithm.fit(x, y, sample_weight=np.ones(len(x)))
