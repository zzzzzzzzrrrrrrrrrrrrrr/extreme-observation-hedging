"""Execute the team's synthetic notebook through public APIs, without a provider or Quarto."""

from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from pathlib import Path
import pickle
from runpy import run_path
from unittest.mock import Mock, patch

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


def test_empirical_account_uses_its_protocol_and_recovers_interrupted_outputs(
    example, tmp_path, monkeypatch
):
    s = example
    sid = s["stock_id"]
    frame = s["reference"].rows.assign(
        stock_can_trade=True,
        market_can_trade=True,
        slow_beta=s["reference"].rows.beta_after,
    )
    fitted = {key: s[key] for key in ("classifier", "temperature", "experts", "direct")}
    fitted.update(
        feature_spec_id=s["feature_id"],
        feature_columns=s["feature_columns"],
        target_prior=s["target_prior"],
        target_prior_id=s["direct"].target_prior_id,
    )
    path = Path(__file__).resolve().parents[1] / "notebooks" / "empirical_accounts.py"
    helpers = run_path(str(path))
    worker = helpers["research_stock"]
    specification = dict(
        feature_spec_id=s["feature_id"],
        reference=asdict(s["ew"]),
        features=asdict(s["features_config"]),
        update_selection=asdict(s["selection"]),
    )
    fitted.update(
        reference_settings=s["ew"],
        feature_settings=s["features_config"],
        selection=s["selection"],
        metadata={},
    )

    def build(ref, settings):
        frame = s["build_features"](ref, settings)
        frame["lagged_abs_market"] = s["features"].lagged_abs_market
        return frame

    tagged = helpers["experiment_features"](
        s["reference"],
        s["features_config"],
        specification,
        fitted,
        build,
    )
    with pytest.raises((KeyError, ValueError)):
        helpers["experiment_features"](
            s["reference"],
            s["features_config"],
            {k: v for k, v in specification.items() if k != "update_selection"},
            fitted,
            build,
        )
    changed = replace(s["features_config"], event_threshold=1)
    with pytest.raises(ValueError, match="feature specification"):
        helpers["experiment_features"](
            s["reference"], changed, specification, fitted, build
        )
    with pytest.raises(ValueError, match="feature specification"):
        helpers["experiment_features"](
            s["reference"],
            changed,
            {
                **specification,
                "features": asdict(changed),
                "feature_spec_id": "changed",
            },
            fitted,
            build,
        )
    revised = helpers["experiment_features"](
        s["reference"],
        changed,
        {**specification, "features": asdict(changed), "feature_spec_id": "changed"},
        {**fitted, "feature_settings": changed, "feature_spec_id": "changed"},
        build,
    )
    assert revised.attrs["feature_spec_id"] == "changed"
    assert (
        revised.is_extreme.fillna(False).sum() > tagged.is_extreme.fillna(False).sum()
    )

    run = partial(
        worker,
        sid,
        frame,
        tagged,
        fitted,
        s["clock"],
        source_id=s["source"],
        selection=s["selection"],
        output=tmp_path,
        checkpoint_inputs=b"toy-study",
        reference_options={"spec_suffix": "-toy", "metadata": {}},
        config=dict(
            start=str(s["dates"][8].date()),
            end=str(s["dates"][-4].date()),
            limits=s["limits"],
            reference=specification["reference"],
            slow_reference=asdict(replace(s["ew"], half_life=9)),
            tail_probability=0.1,
            rolling_window=5,
            rolling_min=3,
            huber_weight_cutoff=0.5,
            band=0.2,
            initial_ratio=0.75,
            revision_horizons=[1, 3],
            cooldown_sessions=2,
            window_admission="by_horizon",
            revision_weighting="equal_date",
        ),
    )
    checkpoint = tmp_path / "checkpoints" / f"{sid}.pkl"
    account = tmp_path / "accounts" / f"{sid}.parquet"
    checkpoint.parent.mkdir()
    account.parent.mkdir()
    wls = Mock(wraps=worker.__globals__["RollingWLS"])
    replay = Mock(wraps=worker.__globals__["replay_returns"])
    with patch.dict(worker.__globals__, RollingWLS=wls, replay_returns=replay):
        result = run()
    expected = result["daily"]
    assert {"EW3", "EW9", "OLS5", "RobustWLS5"} <= set(expected.method)
    with monkeypatch.context() as changed_input:
        changed_input.setitem(tagged.attrs, "feature_spec_id", "stale")
        with pytest.raises(ValueError, match="input feature version"):
            run()
    assert set(result["events"].scoring_horizon) == {1, 3}
    assert (wls.call_args.kwargs["window"], wls.call_args.kwargs["min_nobs"]) == (5, 3)
    u = s["features"].standardized_residual.abs().reset_index(drop=True)
    i = u[u.gt(0.5)].index[0]
    assert wls.call_args.kwargs["weights"][i] == pytest.approx(0.5 / u[i])
    for call in replay.call_args_list:
        assert call.args[2].band.eq(0.2).all()
        assert call.kwargs["policy"].initial_ratio == 0.75
    original = checkpoint.read_bytes()
    with patch.object(
        pd.DataFrame, "to_parquet", side_effect=AssertionError("rewrote intact account")
    ):
        assert run()["runtime"] == result["runtime"]

    account.unlink()
    assert run()["daily"].equals(expected)
    assert checkpoint.read_bytes() == original
    pd.testing.assert_frame_equal(pd.read_parquet(account), expected)

    # A failed repair leaves the last published file intact. A retry replaces it.
    expected.assign(gross_mse=42.0).to_parquet(account, index=False)
    stale = account.read_bytes()

    def interrupt(table, path, **kwargs):
        path.write_bytes(b"interrupted")
        raise OSError("interrupted")

    with monkeypatch.context() as overrides:
        overrides.setattr(pd.DataFrame, "to_parquet", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            run()
    assert account.read_bytes() == stale
    run()
    pd.testing.assert_frame_equal(pd.read_parquet(account), expected)

    incomplete = pickle.loads(original)
    del incomplete["result"]["coverage"]
    altered = pickle.loads(original)
    altered["result"]["daily"] = expected.assign(gross_mse=42.0)
    tampered = pickle.dumps(altered, protocol=5) + original[-sha256().digest_size :]
    assert pickle.loads(tampered)["result"]["daily"].gross_mse.eq(42.0).all()
    for invalid in (original[:32], pickle.dumps(incomplete), tampered):
        checkpoint.write_bytes(invalid)
        recovered = run()
        pd.testing.assert_frame_equal(recovered["daily"], expected)
        assert "coverage" in pickle.loads(checkpoint.read_bytes())["result"]

    run(config={**run.keywords["config"], "band": 0.4})
    assert (
        pickle.loads(checkpoint.read_bytes())["fingerprint"] != altered["fingerprint"]
    )
    later_start = s["dates"][9]
    shorter = run(config={**run.keywords["config"], "start": str(later_start.date())})
    assert shorter["daily"].session.min() == later_start


def test_study_inputs_cover_every_daily_parquet_read_by_replay(tmp_path):
    helper = Path(__file__).resolve().parents[1] / "notebooks" / "empirical_accounts.py"
    verify = run_path(str(helper))["verify_study_inputs"]
    (tmp_path / "daily").mkdir()
    (tmp_path / "manifest.json").write_text("{}")
    frame = pd.DataFrame({"series_id": [1]})
    files = [
        "manifest.json",
        "cohort.parquet",
        "factors.parquet",
        "daily/first.parquet",
    ]
    for name in files[1:]:
        frame.to_parquet(tmp_path / name)
    hashes = {
        name: sha256((tmp_path / name).read_bytes()).hexdigest() for name in files
    }
    verify(tmp_path, hashes)

    extra = tmp_path / "daily" / "second.parquet"
    frame.to_parquet(extra)
    assert len(pd.read_parquet(tmp_path / "daily")) == 2
    with pytest.raises(ValueError, match="Study input"):
        verify(tmp_path, hashes)
    hashes["daily/second.parquet"] = sha256(extra.read_bytes()).hexdigest()
    verify(tmp_path, hashes)
    extra.unlink()
    with pytest.raises(ValueError, match="Study input"):
        verify(tmp_path, hashes)


def test_account_reuse_requires_evidence_for_the_selected_model_pair(example):
    helpers = run_path(
        str(Path(__file__).resolve().parents[1] / "notebooks/empirical_accounts.py")
    )
    temperature = example["temperature"]
    families = temperature.admitted.family_id.unique()
    deltas = dict(
        max_probability_difference=0.0,
        max_state_prediction_difference=0.0,
        max_direct_prediction_difference=0.0,
    )
    comparisons = pd.DataFrame(
        dict(family_id=families, statuses_identical=True, **deltas)
    )
    pair = dict(old_model_sha256="control", corrected_model_sha256="sensitivity")
    baseline = dict(model_sha256="control", configuration_sha256="frozen-settings")
    fitted = dict(
        temperature=temperature,
        metadata=dict(
            fit_input_numeric_identity=True, public_identity_refit_only=True, **deltas
        ),
    )
    identity = dict(
        numeric_training_and_probability_calibration_inputs_identical=True,
        statuses_identical=True,
        **pair,
        **deltas,
    )

    def check(evidence, rows=comparisons, hashes=pair, config="frozen-settings"):
        helpers["require_account_reuse"](
            evidence, rows, fitted, baseline, hashes, config
        )

    check(identity)
    for missing in (*pair, "statuses_identical"):
        with pytest.raises(ValueError, match="account reuse"):
            check({k: v for k, v in identity.items() if k != missing})
    for changed in (
        {**identity, "corrected_model_sha256": "another-model"},
        {**identity, "max_state_prediction_difference": 1e-15},
        {**identity, "statuses_identical": False},
    ):
        with pytest.raises(ValueError, match="account reuse"):
            check(changed)
    for subset in (comparisons.iloc[1:], comparisons.assign(statuses_identical=False)):
        with pytest.raises(ValueError, match="account reuse"):
            check(identity, subset)
    with pytest.raises(ValueError, match="account reuse"):
        check(identity, hashes={**pair, "old_model_sha256": "another-control"})
    with pytest.raises(ValueError, match="account reuse"):
        check(identity, config="changed-settings")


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
        reference=features,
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
    predictors = list(s["settings"]["predictors"])
    x = train.features[predictors].to_numpy(dtype=float)
    labels = train.targets.mechanism.to_numpy()
    admitted = np.isfinite(x).all(axis=1) & train.targets.class_available.to_numpy()
    x, labels = x[admitted], labels[admitted]
    weights = train.weights.to_numpy()[admitted]
    epsilon = s["nb_variance_smoothing"] * x.var(axis=0).max()
    raw = s["nb_classifier"].predict(s["signals"])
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
    assert raw.stage == "raw"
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
