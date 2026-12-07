"""Consequential checks for the aligned fixed-market Step 8 model comparisons."""

import numpy as np
import pandas as pd
import pytest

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
            family_id=[f"{role}-{j // 4}" for j in range(n)],
            innovation_group_id=[f"noise-{role}-{j // 4}" for j in range(n)],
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


@pytest.fixture(scope="module")
def trained():
    frames = [
        role_frame(role, 96, i)
        for i, role in enumerate(("train", "tune", "cal", "test"))
    ]
    features = {"full": ("beta_before", "signal"), "base": ("beta_before",)}
    return frames, fit_suite(*frames[:3], feature_groups=features, target_prior=TARGET)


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
        )
