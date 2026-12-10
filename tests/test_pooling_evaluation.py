"""Matched support, strict alarms and shared-calendar uncertainty for pooling."""

import numpy as np
import pandas as pd
import pytest

from hedging.evaluation.pooling import evaluate_pooling_screen


def _row(focus, block, scenario, method, scores, sign=0):
    return dict(
        focus_id=focus,
        block_id=block,
        scenario=scenario,
        sign=sign,
        method=method,
        **{f"score_{i:02}": value for i, value in enumerate(scores)},
    )


def _calibration():
    return pd.DataFrame(
        _row(i, f"cal-{i // 2}", "baseline", method, [0.0, i * multiplier])
        for i in range(1, 5)
        for method, multiplier in (("single", 1), ("pooled", 2))
    )


def _development():
    rows = []
    for block in ("a", "b"):
        for focus in (10, 11):
            for method in ("single", "pooled"):
                rows.append(_row(focus, block, "baseline", method, [0.0, 0.0]))
                scores = {
                    ("a", "single"): [0.0, 4.0],
                    ("a", "pooled"): [0.0, -9.0],
                    ("b", "single"): [5.0, 0.0],
                    ("b", "pooled"): [8.0, 0.0],
                }[block, method]
                rows.append(_row(focus, block, "B_focal", method, scores, sign=1))
    return pd.DataFrame(rows)


def _evaluate(calibration=None, development=None, **kwargs):
    options = dict(window=2, probability=0.25, draws=100, seed=71)
    options.update(kwargs)
    return evaluate_pooling_screen(
        _calibration() if calibration is None else calibration,
        _development() if development is None else development,
        **options,
    )


def test_hand_computed_thresholds_strict_signed_alarms_and_delays():
    result = _evaluate()
    thresholds = result["thresholds"].set_index("method")
    assert thresholds.threshold.to_dict() == {"single": 4.0, "pooled": 8.0}
    assert thresholds.order_statistic.eq(4).all()
    paths = result["paths"]
    injected = paths.loc[paths.scenario.eq("B_focal")]
    a = injected.loc[injected.block_id.eq("a")].set_index(["focus_id", "method"])
    assert a.loc[(10, "single"), "alarm"] == 0
    assert a.loc[(10, "single"), "delay"] == 2
    assert a.loc[(10, "pooled"), "alarm"] == 1
    assert a.loc[(10, "pooled"), "delay"] == 1
    b = injected.loc[injected.block_id.eq("b")].set_index(["focus_id", "method"])
    assert b.loc[(10, "single"), "delay"] == 0
    assert b.loc[(10, "pooled"), "alarm"] == 0
    paired = result["paired"].set_index("scenario")
    assert paired.loc["B_focal", "alarm_difference"] == 0
    assert paired.loc["B_focal", "delay_difference"] == 0.5


def test_blocks_keep_correlated_stocks_and_scenarios_together():
    result = _evaluate()
    weights = np.random.default_rng(71).multinomial(2, [0.5, 0.5], size=100)
    # Two identical stocks in each block: resampling them separately would
    # invent intermediate outcomes and understate common-calendar uncertainty.
    alarm = weights @ np.array([1.0, -1.0]) / 2
    delay = weights @ np.array([-1.0, 2.0]) / 2
    row = result["paired"].set_index("scenario").loc["B_focal"]
    assert row.finite_draws == 100 and row.undefined_draws == 0
    assert row.alarm_difference_lower == np.quantile(alarm, 0.025)
    assert row.alarm_difference_upper == np.quantile(alarm, 0.975)
    assert row.delay_difference_lower == np.quantile(delay, 0.025)
    assert row.delay_difference_upper == np.quantile(delay, 0.975)
    shuffled = _evaluate(development=_development().sample(frac=1, random_state=3))
    pd.testing.assert_frame_equal(result["paired"], shuffled["paired"])


def test_unavailable_peer_scores_exclude_both_methods_with_coverage():
    frame = _development()
    missing = (
        frame.focus_id.eq(10) & frame.block_id.eq("a") & frame.scenario.eq("B_focal")
    )
    frame.loc[missing & frame.method.eq("pooled"), "score_00"] = np.nan
    result = _evaluate(development=frame)
    rows = result["paths"].loc[missing]
    assert set(rows.status) == {"scores_unavailable", "counterpart_unavailable"}
    assert rows.alarm.isna().all() and rows.delay.isna().all()
    summary = result["summary"].query("scenario == 'B_focal'")
    assert summary.planned_paths.eq(4).all()
    assert summary.supported_paths.eq(3).all()
    assert summary.excluded_paths.eq(1).all()


def test_all_missing_scenario_retains_empty_support_and_undefined_draws():
    frame = _development()
    frame.loc[frame.scenario.eq("B_focal"), ["score_00", "score_01"]] = np.nan
    result = _evaluate(development=frame)
    summary = result["summary"].query("scenario == 'B_focal'")
    assert summary.supported_paths.eq(0).all()
    assert summary.alarm_rate.isna().all() and summary.mean_delay.isna().all()
    row = result["paired"].set_index("scenario").loc["B_focal"]
    assert row.matched_paths == 0 and row.finite_draws == 0
    assert row.undefined_draws == 100 and row.interval_status == "no_common_support"
    assert np.isnan(row.alarm_difference_lower)


def test_missing_bootstrap_support_is_not_conditioned_away():
    frame = _development()
    frame.loc[frame.block_id.eq("b") & frame.scenario.eq("B_focal"), "score_00"] = (
        np.nan
    )
    result = _evaluate(development=frame)
    row = result["paired"].set_index("scenario").loc["B_focal"]
    weights = np.random.default_rng(71).multinomial(2, [0.5, 0.5], size=100)
    assert row.finite_draws == np.count_nonzero(weights[:, 0])
    assert row.undefined_draws > 0
    assert np.isnan(row.alarm_difference_lower)


def test_rejects_omitted_method_duplicate_missing_baseline_and_infinity():
    frame = _development()
    with pytest.raises(ValueError, match="Omitted method"):
        _evaluate(development=frame.iloc[1:])
    with pytest.raises(ValueError, match="unique"):
        _evaluate(development=pd.concat([frame, frame.iloc[[0]]]))
    with pytest.raises(ValueError, match="corresponding baseline"):
        _evaluate(
            development=frame.loc[
                ~(frame.block_id.eq("a") & frame.scenario.eq("baseline"))
            ]
        )
    with pytest.raises(ValueError, match="infinite"):
        _evaluate(development=frame.assign(score_00=np.inf))


def test_omitting_both_methods_cannot_hide_an_entire_intervention_path():
    frame = _development()
    missing = (
        frame.focus_id.eq(10) & frame.block_id.eq("a") & frame.scenario.eq("B_focal")
    )
    with pytest.raises(ValueError, match="Omitted paired scenario"):
        _evaluate(development=frame.loc[~missing])


def test_calibration_uses_common_support_and_rejects_insufficient_paths():
    calibration = _calibration()
    calibration.loc[
        calibration.focus_id.eq(4) & calibration.method.eq("pooled"), "score_00"
    ] = np.nan
    result = _evaluate(calibration=calibration)
    thresholds = result["thresholds"].set_index("method")
    assert thresholds.threshold.to_dict() == {"single": 3.0, "pooled": 6.0}
    assert thresholds.calibration_paths.eq(3).all()
    assert thresholds.excluded_calibration_paths.eq(1).all()
    with pytest.raises(ValueError, match="Too few common calibration"):
        _evaluate(probability=0.05)
    with pytest.raises(ValueError, match="only baseline"):
        _evaluate(calibration=pd.concat([calibration, _development()]))
