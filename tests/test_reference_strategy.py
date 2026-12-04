from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.models.api import Experiment, Forecasts, Signals, forecast_grid
from hedging.models.methods.reference_forecast import (
    carry_forward_levels,
    reference_forecasts,
)
from hedging.features import FEATURE_COLUMNS
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference
from hedging.strategy.decision import hedge_instructions, revision_targets


def reference_fixture():
    clock = TradingCalendar([3, 5, 8, 11, 17, 20, 28, 32], previous_session=2)
    sessions = clock.sessions
    market = pd.DataFrame(
        dict(
            session=sessions,
            available_at=sessions,
            status="observed",
            excess_return=[0.01, -0.01, 0.02, -0.02, 0.03, -0.03, 0.01, 0.01],
            is_terminal=False,
        )
    )
    stock = market.assign(series_id="stock", excess_return=2 * market.excess_return)
    history = prepare_observations(clock, ["stock"], stock, market, market_id="SPY")
    make_pair = PairSelection(
        stock_terminal=False,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=False,
    )
    ref = estimate_reference(
        history,
        ReferenceSettings(half_life=2, min_observations=3, shrinkage=0),
        residual_selection=make_pair,
        update_selection=make_pair,
        start=sessions[0],
        end=sessions[-2],
    )
    return reference_forecasts(
        ref,
        calendar=clock,
        source_id="tape",
        reference_spec_id="EW2",
        method_id="persist-EW2",
    ), ref


def test_historical_post_update_level_uses_only_observed_beta_and_the_actual_target_clock():
    forecast, ref = reference_fixture()
    rows = forecast.rows.set_index(["signal_session", "horizon"])
    assert (
        forecast.experiment is None
        and "training_population_id" not in forecast.provenance
    )
    assert forecast.provenance["reference_spec_id"] == "EW2"
    assert rows.loc[(5, 2), "status"] == "missing_reference"
    assert rows.loc[(8, 2), "target_session"] == 17
    assert rows.loc[(8, 2), "beta_level"] == pytest.approx(2)
    assert rows.loc[(5, 3), "target_session"] == 17
    assert rows.loc[(28, 2), "status"] == "outside_clock"
    saved = carry_forward_levels(
        forecast.signals,
        method_id=forecast.method_id,
        provenance={
            "forecast_rule": "carry_signal_close_estimate",
            "revision_anchor": "EW2",
        },
    )
    pd.testing.assert_frame_equal(saved.rows, forecast.rows)
    assert saved.provenance == {
        "reference_spec_id": "EW2",
        "forecast_rule": "carry_signal_close_estimate",
        "revision_anchor": "EW2",
    }
    with pytest.raises(ValueError):
        replace(
            forecast,
            provenance={**forecast.provenance, "training_population_id": "invented"},
        )
    broken = replace(ref, rows=ref.rows.iloc[1:])
    with pytest.raises(ValueError, match="missing"):
        reference_forecasts(
            broken,
            calendar=forecast.signals.calendar,
            source_id="tape",
            reference_spec_id="EW2",
            method_id="EW",
        )
    revisions = revision_targets(forecast, limits=(0.0, 1.5))
    row = revisions.set_index("signal_session").loc[11]
    assert row.old_hedge == 1.5 and row.target_ratio == pytest.approx(1.5)


def test_reference_forecasts_keep_the_delivered_estimate_when_producer_reuses_its_table():
    forecast, reference = reference_fixture()
    rows = pd.DataFrame(
        {
            "series_id": ["stock"],
            "session": [11],
            "beta_before": [1.0],
            "beta_after": [1.25],
        }
    )
    delivery = replace(reference, rows=rows)
    signal_keys = rows[["series_id", "session"]].copy()
    rows.loc[0, ["session", "beta_after"]] = [17, 3.0]

    published = reference_forecasts(
        delivery,
        calendar=forecast.signals.calendar,
        signal_keys=signal_keys,
        source_id="tape",
        reference_spec_id="independent",
        method_id="carry",
    )
    assert published.rows.signal_session.tolist() == [11, 11]
    assert published.rows.target_session.tolist() == [20, 28]
    assert published.rows.beta_level.tolist() == [1.25, 1.25]


def test_named_fallback_preserves_unavailable_primary_and_uses_only_same_key_and_source():
    reference, _ = reference_fixture()
    inputs = reference.signals
    features = inputs.rows[["series_id", "session"]].assign(
        **dict.fromkeys(FEATURE_COLUMNS, 1.0)
    )
    signals = Signals(features, inputs.calendar, "tape", "features")
    grid = forecast_grid(signals)
    grid["beta_level"] = np.nan
    grid.loc[grid.status.eq("available"), "status"] = "missing_features"
    grid.loc[grid.signal_session.eq(3), ["status", "beta_level"]] = ["available", -2.0]
    primary = Forecasts(
        signals,
        Experiment("E", "P", "D", "1", "features", "W"),
        "M",
        grid,
        {"training_population_id": "simulated"},
    )
    kwargs = dict(strategy_id="M-with-EW", hedge_id="SPY", limits=(-1.0, 1.0), band=0.2)
    with pytest.raises(ValueError, match="market"):
        hedge_instructions(primary, fallback=reference, **{**kwargs, "hedge_id": "QQQ"})
    raw = hedge_instructions(primary, **kwargs).set_index("signal_session")
    assert pd.isna(raw.loc[8, "target_ratio"])
    backed = hedge_instructions(primary, fallback=reference, **kwargs).set_index(
        "signal_session"
    )
    assert backed.loc[3, "target_ratio"] == -1.0
    assert backed.loc[5, "status"] == "missing_features"
    assert backed.loc[
        8,
        [
            "status",
            "primary_status",
            "target_method_id",
            "execution_session",
            "target_session",
            "target_ratio",
        ],
    ].tolist() == ["available", "missing_features", "persist-EW2", 11, 17, 1.0]
    assert pd.isna(backed.loc[8, "beta_level"])
    wrong_source = replace(
        reference,
        signals=replace(inputs, source_id="other"),
        rows=reference.rows.drop(columns=["clock_id", "source_id", "method_id"]),
    )
    with pytest.raises(ValueError, match="source"):
        hedge_instructions(primary, fallback=wrong_source, **kwargs)


def test_reference_initialization_can_precede_the_forecast_clock_and_signal_subset():
    _, ref = reference_fixture()
    short = TradingCalendar([11, 17, 20, 28, 32], previous_session=8)
    request = pd.DataFrame({"series_id": ["stock"], "session": [17]})
    fc = reference_forecasts(
        ref,
        calendar=short,
        signal_keys=request,
        source_id="tape",
        reference_spec_id="EW2",
        method_id="persistent",
    )
    assert fc.rows.target_session.tolist() == [28, 32]
    assert fc.rows.beta_level.tolist() == pytest.approx([2, 2])
    wrong = TradingCalendar([11, 17, 20, 28, 32], previous_session=5)
    with pytest.raises(ValueError, match="preceding"):
        reference_forecasts(
            ref,
            calendar=wrong,
            signal_keys=request,
            source_id="tape",
            reference_spec_id="EW2",
            method_id="persistent",
        )


def test_reference_clock_and_market_are_enforced_at_the_decision_boundary():
    forecast, ref = reference_fixture()
    incorrect = TradingCalendar([3, 5, 8, 11, 17, 20, 28, 42, 45], previous_session=2)
    with pytest.raises(ValueError, match="next"):
        reference_forecasts(
            ref,
            calendar=incorrect,
            source_id="tape",
            reference_spec_id="EW2",
            method_id="EW",
        )
    with pytest.raises(ValueError, match="market"):
        hedge_instructions(
            forecast, strategy_id="s", hedge_id="QQQ", limits=(-1, 1), band=0
        )
    alternate = replace(
        forecast,
        method_id="fallback",
        rows=forecast.rows.drop(columns="method_id").drop(
            columns=["clock_id", "source_id"]
        ),
    )
    with pytest.raises(ValueError, match="market"):
        hedge_instructions(
            forecast,
            fallback=alternate,
            strategy_id="s",
            hedge_id="QQQ",
            limits=(-1, 1),
            band=0,
        )


def test_identical_large_forecast_vintages_preserve_the_common_start():
    forecast, _ = reference_fixture()
    grid = forecast.rows.copy()
    grid.loc[grid.status.eq("available"), "beta_level"] = 1e16
    rows = revision_targets(replace(forecast, rows=grid), limits=(-1, 1))
    eligible = rows.loc[rows.status.eq("available")]
    assert (
        len(eligible) and eligible.target_ratio.tolist() == eligible.old_hedge.tolist()
    )
