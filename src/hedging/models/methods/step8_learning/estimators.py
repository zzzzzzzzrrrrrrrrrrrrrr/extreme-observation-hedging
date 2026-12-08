"""Weighted classifiers and two-horizon beta correction heads for the frozen Step 8 law."""

from dataclasses import dataclass

import numpy as np

from hedging.models.methods._fitting import _fit_scaled

# Same number of tuning choices per algorithm; tuned exclusively on independent families.
CLASS_GRID = {"logit": (0.001, 0.03), "cart": (2, 4), "gbdt": (3, 7), "forest": (3, 6)}
EXPERT_GRID = {"ridge": (0.001, 0.03), "gbdt": (3, 7), "huber": (1.35, 1.8)}
DIRECT_GRID = {name: EXPERT_GRID[name] for name in ("ridge", "gbdt")}
BOOST_ROUNDS = 45


@dataclass
class ConstantResponse:
    value: float

    def predict(self, x):
        return np.full(len(x), self.value)


def fit_classifier(name, setting, x, y, weights, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    if name == "logit":
        return _fit_scaled(
            LogisticRegression(C=1 / setting, max_iter=1500, tol=1e-7),
            x,
            y,
            weights,
        )
    if name == "cart":
        model = DecisionTreeClassifier(
            max_depth=setting, min_samples_leaf=12, random_state=seed
        )
    elif name == "forest":
        model = RandomForestClassifier(
            n_estimators=64,
            max_depth=setting,
            min_samples_leaf=8,
            max_features="sqrt",
            random_state=seed,
            n_jobs=1,
        )
    else:
        model = HistGradientBoostingClassifier(
            max_iter=BOOST_ROUNDS,
            max_leaf_nodes=setting,
            min_samples_leaf=12,
            learning_rate=0.08,
            early_stopping=False,
            random_state=seed,
        )
    return model.fit(x, y, sample_weight=weights / weights.mean())


def raw_prob(model, x):
    # Labels are encoded in canonical N/O/V/B order. Add a fixed numerical floor
    # for unsmoothed tree leaves before computing log loss and temperature scores.
    p = np.maximum(model.predict_proba(x), 1e-12)
    return p / p.sum(axis=1, keepdims=True)


def fit_regression(
    name, setting, x, y, weights, seed, *, ridge_factory, iterations=BOOST_ROUNDS
):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import HuberRegressor

    keep = weights > 0
    x, y, weights = x[keep], y[keep], weights[keep]
    if np.ptp(y) == 0:
        return ConstantResponse(float(y[0]))
    if name == "ridge":
        return ridge_factory(setting).fit(x, y, sample_weight=weights)
    if name == "huber":
        return _fit_scaled(
            HuberRegressor(epsilon=setting, alpha=0.001, max_iter=1000, tol=1e-7),
            x,
            y,
            weights,
        )
    model = HistGradientBoostingRegressor(
        max_iter=iterations,
        max_leaf_nodes=setting,
        min_samples_leaf=12,
        learning_rate=0.08,
        early_stopping=False,
        random_state=seed,
    )
    return model.fit(x, y, sample_weight=weights / weights.mean())


@dataclass
class StudyClassifier:
    """Step 8's prespecified estimator and probability floor for the shared state fit."""

    name: str
    setting: float
    seed: int

    def fit(self, x, y, *, sample_weight):
        from hedging.domain import MECHANISMS

        labels = np.fromiter((MECHANISMS.index(s) for s in y), dtype=int)
        keep = sample_weight > 0
        self.estimator = fit_classifier(
            self.name,
            self.setting,
            x[keep],
            labels[keep],
            sample_weight[keep],
            self.seed,
        )
        return self

    def predict(self, x):
        from hedging.domain import MECHANISMS

        return dict(zip(MECHANISMS, raw_prob(self.estimator, x).T, strict=True))


@dataclass
class StudyRegressor:
    """The configured learner for one shared conditional-beta correction head."""

    name: str
    setting: float
    seed: int
    ridge_factory: object

    def fit(self, x, y, *, sample_weight):
        self.estimator = fit_regression(
            self.name,
            self.setting,
            x,
            y,
            sample_weight,
            self.seed,
            ridge_factory=self.ridge_factory,
        )
        return self.estimator
