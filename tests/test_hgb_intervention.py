"""Binary intervention semantics remain separate from latent state prediction."""

import numpy as np
import pytest

from hedging.models.methods.state.hgb import HGBClassifier, fit_intervention_hgb


SETTINGS = HGBClassifier(
    max_leaf_nodes=7,
    max_iter=12,
    learning_rate=0.05,
    min_samples_leaf=10,
    l2_regularization=1,
    random_state=17,
)


def test_weighted_intervention_probability_and_zero_weight_exclusion():
    # No split is possible: the independent optimum is positive mass / total.
    x = np.ones((160, 2))
    y = np.repeat([0, 1], 80)
    weights = np.repeat([1.0, 3.0], 80)
    fitted = fit_intervention_hgb(x, y, sample_weight=weights, settings=SETTINGS)
    expected = np.full(3, 0.75)
    np.testing.assert_allclose(fitted.predict(np.zeros((3, 2))), expected, atol=1e-12)
    extended = fit_intervention_hgb(
        np.vstack([x, [np.nan, np.inf]]),
        np.r_[y, 2],
        sample_weight=np.r_[weights, 0.0],
        settings=SETTINGS,
    )
    np.testing.assert_array_equal(extended.predict(x), fitted.predict(x))
    assert fitted.predict(np.empty((0, 2))).shape == (0,)
    for bad in (np.zeros((1, 3)), [[np.nan, 0]], [[np.inf, 0]]):
        with pytest.raises(ValueError, match="fitted width and finite"):
            fitted.predict(bad)
    # Adding this diagnostic must not silently relax the state-model contract.
    with pytest.raises(ValueError, match="N/O/V/B"):
        SETTINGS.fit(x, y, sample_weight=weights)


def test_probability_refers_to_label_one_in_either_estimator_column_order(monkeypatch):
    class ReversedLabels:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y, **kwargs):
            self.classes_ = np.array([1, 0])
            self.n_features_in_ = x.shape[1]
            return self

        def predict_proba(self, x):
            return np.tile([0.8, 0.2], (len(x), 1))

    monkeypatch.setattr(
        "sklearn.ensemble.HistGradientBoostingClassifier", ReversedLabels
    )
    fitted = fit_intervention_hgb(
        [[0], [1]], [0, 1], sample_weight=[1, 1], settings=SETTINGS
    )
    np.testing.assert_array_equal(fitted.predict([[2], [3]]), [0.8, 0.8])


@pytest.mark.parametrize(
    ("x", "y", "weights"),
    [
        ([[0], [1]], [0, 1], [0, 0]),
        ([[0], [1]], [0, 1], [1, 0]),
        ([[0], [1]], [0, 2], [1, 1]),
        ([[0], [1]], [0.0, 1.0], [1, 1]),
        ([[0], [1]], ["N", "B"], [1, 1]),
        ([[0], [1]], [0, 1], [-1, 1]),
        ([[0], [1]], [0, 1], [np.nan, 1]),
        ([[0], [1]], [0, 1], [np.inf, 1]),
        ([[0], [np.nan]], [0, 1], [1, 1]),
        ([[0], [np.inf]], [0, 1], [1, 1]),
        ([[0], [1]], [0, 1], [1]),
        ([[0], [1]], [0], [1, 1]),
        ([[], []], [0, 1], [1, 1]),
    ],
)
def test_invalid_intervention_training(x, y, weights):
    with pytest.raises(ValueError):
        fit_intervention_hgb(x, y, sample_weight=weights, settings=SETTINGS)
