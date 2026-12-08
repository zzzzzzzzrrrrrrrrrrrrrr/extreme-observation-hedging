"""Synthetic transfer, frozen-home threshold and common-support oracles."""

from dataclasses import replace
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hedging.domain import (
    MECHANISMS,
    PairSelection,
    TradingCalendar,
    prepare_observations,
)
from hedging.evaluation import evaluate_beta_forecasts
from hedging.evaluation.alarms import calibrate_alarm, paired_alarm_summary
from hedging.models import Experiment, Forecasts, Signals
from hedging.models.api import forecast_grid
from hedging.models.methods.reference_forecast import reference_forecasts
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference
from hedging.strategy.accounting import ReplayPolicy


@pytest.fixture
def body(monkeypatch):
    """Load notebook neighbors by their explicit files without changing sys.path."""
    import sys

    directory = Path(__file__).parents[1] / "notebooks"
    for name in (
        "fullstack_models",
        "fullstack_experiment",
        "fullstack_evaluation",
        "body_evaluation",
    ):
        spec = importlib.util.spec_from_file_location(name, directory / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return module


def test_transfer_scores_actual_dgp_but_preserves_both_distinct_plan_identities(body):
    clock = TradingCalendar(range(8), previous_session=-1)
    rows = pd.DataFrame(
        [
            dict(series_id=state, session=day, beta_before=1.0)
            for state in MECHANISMS
            for day in (1, 2)
        ]
    )
    rows.attrs.update(
        generation_id="actual-H-source", dgp_id="actual-H", dgp_version="v1"
    )
    signals = Signals(
        rows,
        clock,
        "actual-H-source",
        "features",
        transfer_id="A-to-H/v1",
        feature_columns=("beta_before",),
    )
    training = Experiment(
        "A-fit", "A-training-plan", "training-A", "v1", "features", "weights"
    )
    grid = forecast_grid(signals)
    forecast = Forecasts(
        signals,
        training,
        body.MIXTURE_METHOD,
        grid.assign(beta_level=2.0),
        {"training_population_id": "A-training-population"},
    )
    with pytest.raises(ValueError, match="transfer"):
        replace(forecast, signals=replace(signals, transfer_id=None))
    actual = forecast.evaluation_rows()
    expected = grid.assign(
        source_id=signals.source_id,
        clock_id=clock.clock_id,
        plan_id="H-evaluation-plan",
        feature_spec_id="features",
        dgp_id="actual-H",
        dgp_version="v1",
        mechanism=grid.series_id,
        split="final_evaluation",
        true_beta=1.0,
        truth_status="available",
        base_weight=1.0,
    ).drop(columns="status")
    original_actual, original_expected = (
        actual.copy(deep=True),
        expected.copy(deep=True),
    )
    prior = dict.fromkeys(MECHANISMS, 0.25)
    with pytest.raises(ValueError, match="plan_id"):
        evaluate_beta_forecasts(
            expected,
            {"A::mixture": actual},
            calendar=clock,
            role="final_evaluation",
            target_prior=prior,
            allowed_exclusions=set(),
        )
    result = body.evaluate_transfer_beta(
        expected, {"A::mixture": actual}, calendar=clock, target_prior=prior
    )
    assert result.summary.mse.eq(1).all()
    assert result.paired.evaluation_plan_id.eq("H-evaluation-plan").all()
    pd.testing.assert_frame_equal(actual, original_actual)
    pd.testing.assert_frame_equal(expected, original_expected)
    with pytest.raises(ValueError, match="dgp_id"):
        body.evaluate_transfer_beta(
            expected,
            {"A::mixture": actual.assign(dgp_id="training-A")},
            calendar=clock,
            target_prior=prior,
        )


def _paths(prefix, n, scores):
    records = []
    for family in range(n):
        for state in MECHANISMS:
            for offset in range(22):
                b = scores(family, state, offset)
                records.append(
                    dict(
                        family_id=f"{prefix}-{family:03d}",
                        innovation_group_id=f"{prefix}-group-{family:03d}",
                        mechanism=state,
                        offset=offset,
                        source_id=f"{prefix}-source-{family}",
                        N=(1 - b) / 3,
                        O=(1 - b) / 3,
                        V=(1 - b) / 3,
                        B=b,
                    )
                )
    return pd.DataFrame(records)


def test_home_threshold_is_frozen_and_paired_calibration_resamples_do_not_break_identity():
    calibration = _paths("cal", 20, lambda family, state, offset: (family + 1) / 100)
    assessment = _paths("eval", 4, lambda family, state, offset: 0.17 + family / 100)
    frozen = {
        env: calibrate_alarm(calibration.copy(), training_environment=env)
        for env in ("A", "H")
    }
    result = paired_alarm_summary(
        frozen, {"A": assessment, "H": assessment.copy()}, draws=99, seed=7
    )
    differences = result["intervals"].query('training_environment == "H-A"')
    assert differences[["estimate", "lower", "upper"]].eq(0).all().all()
    assert result["per_family"].threshold.eq(0.2).all()
    assert not result[
        "per_family"
    ].alarm.any()  # Strict greater-than, including 0.20 ties.
    foreign = assessment.copy()
    use = foreign.mechanism.eq("N")
    foreign.loc[use, ["N", "O", "V", "B"]] = [0.01, 0.01, 0.01, 0.97]
    changed = paired_alarm_summary(
        frozen, {"A": foreign, "H": foreign.copy()}, draws=9, seed=7
    )
    assert changed["per_family"].threshold.eq(0.2).all()
    assert changed["per_family"].query('mechanism == "N"').alarm.all()
    directions = differences.set_index(["mechanism", "metric"]).favorable_difference
    assert directions["B", "mean_capped_delay"] == "negative"
    assert directions["N", "mean_capped_delay"] == "positive"
    wrong = {**frozen, "H": {**frozen["H"], "threshold": 0.97}}
    with pytest.raises(ValueError, match="Frozen threshold"):
        paired_alarm_summary(wrong, {"A": foreign, "H": foreign}, draws=9)


def _replay_fixture(body, missing_prior=False):
    clock = TradingCalendar(range(20), previous_session=-1)
    x = np.array([0.01, -0.02, 0.03, -0.01] * 5)
    stock = pd.DataFrame(
        dict(
            series_id="stock",
            session=clock.sessions,
            excess_return=2 * x,
            status="observed",
            available_at=clock.sessions,
            is_terminal=False,
        )
    )
    market = pd.DataFrame(
        dict(
            session=clock.sessions,
            excess_return=x,
            status="observed",
            available_at=clock.sessions,
        )
    )
    history = prepare_observations(clock, ["stock"], stock, market, market_id="SPY")
    selection = PairSelection(
        stock_terminal=False,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=False,
    )
    reference = estimate_reference(
        history,
        ReferenceSettings(half_life=3, min_observations=3, shrinkage=0.1),
        residual_selection=selection,
        update_selection=selection,
        start=0,
        end=19,
    )
    forecasts = {
        method: reference_forecasts(
            reference,
            calendar=clock,
            source_id="same-real-source",
            reference_spec_id="EW",
            method_id=method,
        )
        for method in (body.EW_METHOD, body.DIRECT_METHOD, body.MIXTURE_METHOD)
    }
    if missing_prior:
        direct = forecasts[body.DIRECT_METHOD]
        rows = direct.rows.copy()
        rows.loc[rows.signal_session.eq(9), ["beta_level", "status"]] = [
            np.nan,
            "missing_reference",
        ]
        forecasts[body.DIRECT_METHOD] = replace(direct, rows=rows)
    features = reference.rows[["series_id", "session"]].assign(
        is_extreme=lambda frame: frame.session.eq(10)
    )
    policy = ReplayPolicy(
        1.0, 1.0, (-1.0, 3.0), 0.0, 0.0, "first_tradable_close", initial_ratio=1.0
    )
    result = body.replay_and_revisions(
        history,
        reference,
        features,
        SimpleNamespace(forecasts=forecasts),
        policy=policy,
        first=2,
        last=19,
        score_first=6,
        score_last=18,
        events_first=6,
        events_last=16,
        selection=selection,
        source_id="same-real-source",
        execution_facts=features[["series_id", "session"]].assign(
            stock_can_trade=True, market_can_trade=True
        ),
        expected_signals=range(3, 18),
    )
    return clock, result


def test_five_method_event_support_is_reconciled_again_and_duplicate_ew_must_match(
    body,
):
    clock, a = _replay_fixture(body, missing_prior=True)
    _, h = _replay_fixture(body)
    assert a["event_paired"].empty and len(h["event_paired"]) == 3
    common = body._common_replay_events(
        {"A": a, "H": h},
        calendar=clock,
        series_ids=["stock"],
        source_id="same-real-source",
        first=6,
        last=18,
    )
    assert set(common["replay-summary"].method) == set(body.METHODS)
    assert common["event-paired"].empty
    assert len(common["event-summary"]) == 5
    different = h["replays"][body.EW_METHOD].copy()
    different.loc[different.session.eq(10), "gross_excess_return"] += 0.001
    h["replays"][body.EW_METHOD] = different
    with pytest.raises(AssertionError):
        body._common_replay_events(
            {"A": a, "H": h},
            calendar=clock,
            series_ids=["stock"],
            source_id="same-real-source",
            first=6,
            last=18,
        )


def test_real_pair_entry_preserves_all_500_synthetic_stocks_and_joint_calendar(
    body, tmp_path
):
    clock, original = _replay_fixture(body)

    def expand(frame):
        return pd.concat(
            [frame.assign(series_id=sid) for sid in range(500)], ignore_index=True
        )

    paths = {}
    for training in ("A", "H"):
        path = tmp_path / training
        path.mkdir()
        paths[training] = path
        for name in ("replays", "revision_rows"):
            frame = pd.concat(
                [
                    expand(frame).assign(method_id=method)
                    for method, frame in original[name].items()
                ],
                ignore_index=True,
            )
            frame.to_parquet(path / (name.replace("_", "-") + ".parquet"), index=False)
        for name in ("events", "instruction_audit"):
            expand(original[name]).to_parquet(
                path / (name.replace("_", "-") + ".parquet"), index=False
            )
    protocol = {
        "inference": dict(
            draws=9, confidence=0.95, seed=1, real_calendar_block_length=3
        )
    }
    destination = tmp_path / "comparison"
    result = body.pair_real_development(
        paths, calendar=clock, first=6, last=18, protocol=protocol, output=destination
    )
    assert result["audit"]["fixed_cohort_stocks"] == 500
    assert len(result["means"]) == 5
    assert result["paired_intervals"][["estimate", "lower", "upper"]].eq(0).all().all()
    daily = pd.read_parquet(destination / "replay-daily.parquet")
    assert daily.paired_stocks.eq(500).all()
    assert len(daily) == 13 * 5
    paired = pd.read_parquet(destination / "replay-paired.parquet")
    assert paired.groupby("method").size().eq(500 * 13).all()
    assert (destination / "replay-summary.csv").is_file()
