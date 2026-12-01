"""Execute the team's synthetic notebook through public APIs, without a provider or Quarto."""

from dataclasses import replace
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

from hedging.samples import SamplePlan, build_samples
from hedging.models.training import prepare_population
from hedging.evaluation import evaluate_beta_forecasts


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    notebook = (
        Path(__file__).resolve().parents[1] / "notebooks" / "synthetic-replay.ipynb"
    )
    scope = {}
    cells = [
        cell.source
        for cell in nbformat.read(notebook, as_version=4).cells
        if cell.cell_type == "code"
    ]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MPLBACKEND", "Agg")
        patch.setenv("MPLCONFIGDIR", str(tmp_path_factory.mktemp("mpl")))
        for cell in cells:
            exec(compile(cell, str(notebook), "exec"), scope)
        yield scope
        scope["plt"].close("all")


def test_notebook_prices_to_models_to_independent_accounts_and_paired_scores(example):
    scope = example

    events, accounts, forecasts = scope["a"], scope["daily"], scope["forecasts"]
    assert forecasts["reference"].experiment is None
    assert set(scope["expected_beta"].split) == {"tuning"}
    assert scope["beta_errors"].summary.paired_windows.gt(0).all()
    assert set(events.summary.scoring_horizon) == {1, 5}
    assert events.summary.paired_events.gt(0).all()
    n = len(scope["clock"].sessions)
    expected_accounts = {
        f"{name}-band-{band}" for name in forecasts for band in (0.0, 0.2)
    }
    assert set(accounts) == expected_accounts
    assert len(scope["b"].coverage) == len(expected_accounts) * n
    assert "naive-bayes" in set(scope["beta_errors"].summary.method)
    for days in accounts.values():
        assert days.series_id.nunique() == 1 and len(days) == n
        assert days.iloc[0].stock_shares > 0 and days.iloc[-1].stock_shares == 0
        assert days.iloc[-1].hedge_shares == 0
        assert days.transaction_cost.sum() > 0
        np.testing.assert_allclose(
            days.equity - days.beginning_equity, days.net_pnl, atol=1e-11
        )
    assert scope["interval"].finite_draws == scope["interval"].draws


def test_training_family_cannot_be_scored_as_held_out_under_a_different_plan(example):
    s = example
    family = next(
        f for name, f in s["families"].items() if s["roles"][name] == "training"
    )
    clock = family.history.calendar
    plan = SamplePlan(
        family.path_manifest,
        family_splits={family.family_id: "tuning"},
        calendars=[clock],
    )
    features = family.feature_artifact(
        s["observable_features"],
        feature_spec_id=s["feature_id"],
    )
    batch = build_samples(
        features,
        family.truth,
        clock,
        plan=plan,
        path_ids=family.path_manifest.series_id,
        feature_columns=s["feature_columns"],
        first_signal=9,
        last_signal=20,
        last_target=20,
    )
    heldout = prepare_population(
        [batch],
        plan=plan,
        experiment=replace(s["experiment"], plan_id=plan.plan_id),
        role="tuning",
        windows=(9, 20, 20),
        weights=1.0,
        feature_columns=s["feature_columns"],
    )
    result = s["direct"].predict(heldout.signals()[0])
    with pytest.raises(ValueError, match="plan_id"):
        evaluate_beta_forecasts(
            heldout.evaluation_targets(plan),
            {"model": result.evaluation_rows()},
            calendar=clock,
            role="tuning",
            target_prior=s["target_prior"],
            allowed_exclusions={"outside_clock", "missing_features"},
            allowed_truth_exclusions={
                "outside_clock",
                "outside_path",
                "outside_target_window",
                "missing_beta",
            },
        )


def test_alternative_classifier_matches_independent_gaussian_likelihood(example):
    """An actual alternative fit produces the probabilities consumed by replay.

    The oracle derives weighted Gaussian means/variances from admitted rows;
    it does not use fitted estimator parameters or the production fitter.
    """
    s = example
    train = s["train"]
    predictors = list(s["nb_predictors"])
    x = train.features[predictors].to_numpy(dtype=float)
    labels = train.targets.mechanism.to_numpy()
    admitted = np.isfinite(x).all(axis=1) & train.targets.class_available.to_numpy()
    x, labels = x[admitted], labels[admitted]
    weights = train.weights.to_numpy()[admitted]
    epsilon = s["nb_variance_smoothing"] * x.var(axis=0).max()
    raw = s["predict_naive_bayes"](s["signals"])
    row = raw.rows.loc[raw.rows.status.eq("available")].iloc[0]
    signal = s["signals"].rows
    query = signal.loc[signal.session.eq(row.signal_session), predictors].to_numpy(
        dtype=float
    )[0]
    scores = []
    for state in s["MECHANISMS"]:
        mask = labels == state
        mu = np.average(x[mask], weights=weights[mask], axis=0)
        variance = (
            np.average((x[mask] - mu) ** 2, weights=weights[mask], axis=0) + epsilon
        )
        prior = weights[mask].sum() / weights.sum()
        scores.append(
            np.log(prior)
            - 0.5 * np.sum(np.log(2 * np.pi * variance) + (query - mu) ** 2 / variance)
        )
    expected = np.exp(np.array(scores) - max(scores))
    expected /= expected.sum()
    np.testing.assert_allclose(
        row[list(s["MECHANISMS"])].to_numpy(dtype=float), expected
    )
    assert raw.stage == "raw" and s["nb_adjusted"].stage == "target_adjusted"
    assert s["forecasts"]["naive-bayes"].provenance["classifier"] == "toy-naive-bayes-A"


def test_new_feature_uses_previous_market_session_and_has_no_future_dependence(example):
    """Hand-computed price returns and a future-only perturbation protect timing."""
    s = example
    dates = s["dates"]
    raw_market = s["quotes"].hedge.to_numpy()
    returns = raw_market / np.r_[100.0, raw_market[:-1]] - 1
    expected = np.r_[np.nan, np.abs(returns[:-1])]
    np.testing.assert_allclose(
        s["features"].lagged_abs_market, expected, equal_nan=True
    )

    cutoff = dates[12]
    at_close = s["observed"].at_session_closes()
    market = pd.DataFrame(
        dict(
            session=dates,
            available_at=dates,
            is_terminal=False,
            status="observed",
            excess_return=at_close.market_excess,
        )
    )
    stock = market.assign(series_id=s["stock_id"], excess_return=at_close.stock_excess)
    market.loc[market.session > cutoff, "excess_return"] += 0.2
    stock.loc[stock.session > cutoff, "excess_return"] -= 0.2
    changed = s["prepare_observations"](
        s["clock"], [s["stock_id"]], stock, market, market_id=s["hedge_id"]
    )
    altered = s["observable_features"](changed)
    past = s["features"].loc[
        s["features"].session <= cutoff, list(s["feature_columns"])
    ]
    np.testing.assert_allclose(
        altered.loc[altered.session <= cutoff, list(s["feature_columns"])].to_numpy(
            dtype=float
        ),
        past.to_numpy(dtype=float),
        equal_nan=True,
    )
    # A missing market session remains a gap; a lag must not jump to the prior valid return.
    gap = dates[8]
    market.loc[market.session.eq(gap), ["status", "excess_return"]] = [
        "missing",
        np.nan,
    ]
    missing = s["prepare_observations"](
        s["clock"], [s["stock_id"]], stock, market, market_id=s["hedge_id"]
    )
    lagged = s["observable_features"](missing).set_index("session").lagged_abs_market
    assert np.isnan(lagged.loc[dates[9]])
