"""Consumers can enter through a provider adapter or the observable path contract."""

from dataclasses import replace
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.real_data import prepare_ciz_observations
from hedging.features.methods.causal import FeatureSettings, build_features
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference


def test_real_and_simulated_observables_give_identical_states_and_features():
    days = pd.date_range("2014-01-06", periods=5, freq="B")
    previous = pd.Timestamp("2014-01-03")
    clock = TradingCalendar(days, previous_session=previous)
    market = np.array([0.02, 0.0, -0.01, 0.03, 0.01])
    stock = np.array([0.04, 0.01, -0.03, 0.08, -0.10])
    ends = [None, False, False, False, True]
    present = [0, 1, 3, 4]  # Wednesday has a hedge quote but no stock record.
    dates_before = [previous, *days[:-1]]
    raw_market = pd.DataFrame(
        {
            "permno": 900,
            "dlycaldt": days,
            "dlyprevdt": dates_before,
            "dlyret": market,
            "dlydelflg": "N",
            "dlyvol": 50,
            "dlyprcflg": "TR",
            "conditionaltype": "RW",
            "tradingstatusflg": "A",
            "dlyretmissflg": "NA",
            "dlyretdurflg": "D1",
        }
    )
    raw_stock = raw_market.assign(
        permno=17, dlyret=stock, dlydelflg=[None, "N", "N", "N", "Y"]
    )
    ciz = prepare_ciz_observations(
        pd.concat([raw_market, raw_stock.iloc[present]]),
        pd.DataFrame({"date": days, "rf": 0.1}),
        [17],
        market_id=900,
        calendar=clock,
        rf_unit="percent",
    )
    market_input = pd.DataFrame(
        {
            "session": days,
            "available_at": days,
            "excess_return": market - 0.001,
            "status": "observed",
        }
    )
    stock_input = market_input.assign(
        series_id=17, excess_return=stock - 0.001, is_terminal=ends
    )
    simulation_input = prepare_observations(
        clock, [17], stock_input.iloc[present], market_input, market_id="synthetic"
    )
    measure = PairSelection(
        stock_unknown=True,
        stock_terminal=True,
        market_unknown=False,
        market_terminal=False,
    )
    update = PairSelection(
        stock_unknown=True,
        stock_terminal=False,
        market_unknown=False,
        market_terminal=False,
    )
    fit = ReferenceSettings(half_life=2, min_observations=2, shrinkage=0.1)
    z = FeatureSettings(
        lookback_sessions=3,
        min_periods=2,
        fast_half_life=1,
        slow_half_life=3,
        beta_shrinkage=0.1,
        event_threshold=2,
    )
    outputs = [
        estimate_reference(
            h,
            fit,
            start=days[0],
            end=days[-1],
            residual_selection=measure,
            update_selection=update,
        )
        for h in (ciz.history, simulation_input)
    ]
    assert_frame_equal(outputs[0].rows, outputs[1].rows)
    features = [build_features(r, z) for r in outputs]
    assert_frame_equal(*features)
    assert np.isfinite(features[0].standardized_residual.iloc[-1])
    assert not outputs[0].rows.update_applied.iloc[-1]


def test_team_example_runs_all_public_stages_from_an_empty_namespace():
    guide = Path(__file__).resolve().parents[1] / "docs" / "reference-simulation.md"
    blocks = re.findall(
        r"^```python\n(.*?)^```$", guide.read_text(encoding="utf-8"), re.M | re.S
    )
    scope = {}
    for block in blocks:
        exec(compile(block, str(guide), "exec"), scope)
    assert scope["family"].calibration_id == scope["cal"].artifact_id
    targets = scope["samples"].targets
    # Four sibling paths with 12 signal dates; the last 2 or 3 lack those targets.
    assert len(targets) == 4 * 12
    assert (targets.split == "training").all()
    assert set(targets.mechanism) == {"N", "O", "V", "B"}
    assert targets.beta_available_2.sum() == 4 * 10
    assert targets.beta_available_3.sum() == 4 * 9
    assert len(scope["y_correction"]) == 4 * 10

    with pytest.raises(ValueError, match="warm-up"):
        scope["build_samples"](
            scope["features"],
            scope["family"].truth,
            scope["sim"].calendar,
            reference=scope["features"],
            feature_columns=scope["FEATURE_COLUMNS"],
            plan=scope["plan"],
            path_ids=scope["training_ids"],
            first_signal=scope["family"].first_signal_session - 1,
            last_signal=scope["days_sim"][-1],
            last_target=scope["days_sim"][-1],
        )

    # Replaying the same family/tokens under another B law keeps the observable
    # keys stable. Even identical keys cannot authorize a cross-version join.
    family = scope["family"]
    changed = scope["simulate_family"](
        scope["cal"],
        replace(family.settings, beta_jump_probability=1.0),
        seed=family.seed,
        family_id=family.family_id,
        path_ids=scope["private_tokens"],
    )
    assert changed.history.series_ids.equals(family.history.series_ids)
    with pytest.raises(ValueError, match="generation"):
        scope["build_samples"](
            scope["features"],
            changed.truth,
            scope["sim"].calendar,
            reference=scope["features"],
            feature_columns=scope["FEATURE_COLUMNS"],
            plan=scope["plan"],
            path_ids=scope["training_ids"],
            first_signal=9,
            last_signal=20,
            last_target=20,
        )
