"""Independent numerical oracles for the extracted evaluation entry points."""

import numpy as np
import pandas as pd
import pytest

from hedging.domain import MECHANISMS, TradingCalendar
from hedging.evaluation.alarms import (
    alarm_summary,
    calibrate_alarm,
    paired_alarm_summary,
)
from hedging.evaluation.inference import (
    summarize_development,
    summarize_real_comparison,
    summarize_simulation_comparison,
)
from hedging.evaluation.probabilities import probability_diagnostics


def test_probability_losses_keep_class_mass_explicit_weights_and_zero_probabilities():
    truth = pd.DataFrame(
        {"series_id": range(5), "session": 0, "mechanism": ["N", "N", "O", "V", "B"]}
    )
    assigned = np.array([0.7, 0.7, 0.0, 0.3, 0.4])
    probabilities = truth[["series_id", "session"]].copy()
    for state in MECHANISMS:
        probabilities[state] = np.where(
            truth.mechanism.eq(state), assigned, (1 - assigned) / 3
        )
    losses = -np.log(np.maximum(assigned, np.finfo(float).tiny))
    brier = (1 - assigned) ** 2 * (1 + 1 / 3)
    for declared, weights in (
        (truth, np.array([1 / 8, 1 / 8, 1 / 4, 1 / 4, 1 / 4])),
        (
            truth.assign(effective_weight=[1, 1, 2, 3, 4]),
            np.array([1, 1, 2, 3, 4]) / 11,
        ),
    ):
        result = probability_diagnostics(
            probabilities.iloc[::-1], probabilities, declared
        )
        total = result["summary"].query('stage == "raw" and mechanism == "all"').iloc[0]
        assert total.log_loss == pytest.approx(losses @ weights)
        assert total.brier == pytest.approx(brier @ weights)
        assert total.zero_true_probabilities == 1
        np.testing.assert_allclose(
            result["rows"].query('stage == "raw"').effective_weight, weights
        )
    with pytest.raises(ValueError, match="match exactly"):
        probability_diagnostics(probabilities.iloc[:-1], probabilities, truth)


def test_single_fit_alarm_cutoff_uses_home_maxima_and_strict_exceedance():
    def paths(prefix, count, assessment):
        rows = []
        for family in range(count):
            for state in MECHANISMS if assessment else ("N",):
                for offset in range(22):
                    score = (
                        (0.3 if state == "B" and offset >= 3 else 0.2)
                        if assessment
                        else (family + 1) / 100
                    )
                    rows.append(
                        dict(
                            family_id=f"{prefix}-{family}",
                            innovation_group_id=f"{prefix}-{family // 2}",
                            mechanism=state,
                            offset=offset,
                            N=(1 - score) / 3,
                            O=(1 - score) / 3,
                            V=(1 - score) / 3,
                            B=score,
                        )
                    )
        return pd.DataFrame(rows)

    calibration, assessment = paths("home", 20, False), paths("eval", 4, True)
    result = alarm_summary(calibration, assessment, draws=19, seed=7)
    assert result["threshold"] == 0.2
    assert result["threshold_rank"] == 20
    summary = result["summary"].set_index("mechanism")
    assert summary.loc["B", "alarm_rate"] == 1
    assert summary.loc["B", "mean_capped_delay"] == 3
    assert summary.loc[["N", "O", "V"], "alarm_rate"].eq(0).all()
    assert summary.loc[["N", "O", "V"], "mean_capped_delay"].eq(22).all()
    assessment["innovation_group_id"] = "home-0"
    with pytest.raises(ValueError, match="independent families/groups"):
        alarm_summary(calibration, assessment, draws=19, seed=7)


def test_summary_protocols_preserve_distinct_missing_group_bootstraps():
    methods = ("candidate", "direct", "reference")
    comparisons = (("candidate", "reference"),)
    beta = pd.DataFrame(
        [
            dict(
                family_id=family,
                innovation_group_id=family,
                horizon=horizon,
                method=method,
                mse=(index + 1.0) if family == 0 else np.nan,
            )
            for family in range(3)
            for horizon in (2, 3)
            for index, method in enumerate(methods)
        ]
    )
    replay = beta.loc[beta.horizon.eq(2)].rename(columns={"mse": "gross_mse"})
    settings = dict(draws=99, confidence=0.95, seed=8)
    means, intervals = summarize_simulation_comparison(
        beta,
        replay,
        inference=settings,
        environment_id="synthetic",
        methods=methods,
        comparisons=comparisons,
    )
    assert means.planned_families.eq(3).all()
    assert means.paired_families.eq(1).all()
    assert intervals.estimate.eq(-2).all()
    assert intervals.finite_draws.between(1, 98).all()
    assert intervals.status.eq("undefined_bootstrap_draws").all()
    assert intervals[["lower", "upper"]].isna().all().all()

    clock = TradingCalendar(range(3), previous_session=-1)
    daily = pd.DataFrame(
        [
            dict(session=session, method=method, gross_mse=index + 1.0, paired_stocks=1)
            for session in range(3)
            for index, method in enumerate(methods)
        ]
    )
    development = summarize_development(
        beta,
        replay,
        daily,
        calendar=clock,
        first=0,
        last=2,
        uncertainty={**settings, "real_calendar_block_length": 1},
        methods=methods,
        comparisons=comparisons,
    )
    simulation = development["paired_intervals"].query('domain != "real_hedge"')
    assert simulation.independent_groups.eq(1).all()
    assert simulation.status.eq("fewer_than_two_independent_groups").all()
    assert simulation.finite_draws.eq(0).all()


@pytest.mark.parametrize(
    "damage",
    ["missing_method", "unequal_support", "negative_count", "fractional_count"],
)
def test_real_comparison_rejects_mismatched_deliveries_and_stock_support(damage):
    daily = pd.DataFrame(
        {
            "session": [0, 0, 1, 1],
            "method": ["A", "H", "A", "H"],
            "gross_mse": [1.0, 2.0, 100.0, 101.0],
            "paired_stocks": 1.0,
        }
    )
    if damage == "missing_method":
        daily = daily.iloc[:-1]
        error = "missing a method delivery"
    else:
        if damage == "unequal_support":
            daily.loc[3, "gross_mse"] = np.nan
        else:
            daily.loc[daily.session.eq(1), "paired_stocks"] = (
                -1 if damage == "negative_count" else 0.5
            )
        error = "explicit paired stock-days"
    with pytest.raises(ValueError, match=error):
        summarize_real_comparison(
            daily,
            calendar=TradingCalendar(range(2), previous_session=-1),
            first=0,
            last=1,
            inference=dict(
                draws=9, confidence=0.95, seed=1, real_calendar_block_length=1
            ),
            environment_id="synthetic",
            methods=("A", "H"),
            comparisons=(("H", "A"),),
        )


@pytest.mark.parametrize(
    "damage",
    [
        "changed_horizon_group",
        "changed_replay_group",
        "missing_horizon",
        "missing_replay",
    ],
)
def test_simulation_comparison_rejects_changed_family_schedules_and_groups(damage):
    beta = pd.DataFrame(
        [
            dict(
                family_id=family,
                innovation_group_id=family,
                horizon=horizon,
                method=method,
                mse=1.0,
            )
            for family in range(2)
            for horizon in (2, 3)
            for method in ("A", "H")
        ]
    )
    replay = beta.loc[beta.horizon.eq(2)].rename(columns={"mse": "gross_mse"})
    if damage == "changed_horizon_group":
        beta.loc[beta.family_id.eq(1) & beta.horizon.eq(3), "innovation_group_id"] = 2
        error = "cannot change its independent innovation group"
    elif damage == "changed_replay_group":
        replay.loc[replay.family_id.eq(1), "innovation_group_id"] = 2
        error = "disagree on shared innovations"
    elif damage == "missing_horizon":
        beta = beta.loc[~(beta.family_id.eq(1) & beta.horizon.eq(3))]
        error = "Every planned family needs both"
    else:
        replay = replay.loc[replay.family_id.eq(0)]
        error = "same planned families"
    with pytest.raises(ValueError, match=error):
        summarize_simulation_comparison(
            beta,
            replay,
            inference=dict(draws=9, confidence=0.95, seed=1),
            environment_id="synthetic",
            methods=("A", "H"),
            comparisons=(("H", "A"),),
        )


@pytest.mark.parametrize("paired", [False, True])
def test_alarm_bootstrap_retains_draws_without_a_finite_calibration_threshold(paired):
    def paths(prefix, count):
        rows = pd.MultiIndex.from_product(
            [range(count), MECHANISMS, range(22)],
            names=["family_number", "mechanism", "offset"],
        ).to_frame(index=False)
        score = np.where((prefix == "eval") & rows.mechanism.eq("B"), 0.3, 0.2)
        return rows.assign(
            family_id=rows.family_number.map(lambda number: f"{prefix}-{number:02}"),
            innovation_group_id=rows.family_number.map(
                lambda number: f"{prefix}-{'small' if number == count - 1 else 'large'}"
            ),
            source_id=prefix,
            N=(1 - score) / 3,
            O=(1 - score) / 3,
            V=(1 - score) / 3,
            B=score,
        )

    calibration, assessment = paths("home", 20), paths("eval", 2)
    if paired:
        frozen = {
            environment: calibrate_alarm(calibration, training_environment=environment)
            for environment in ("A", "H")
        }
        result = paired_alarm_summary(
            frozen, {"A": assessment, "H": assessment}, draws=2, seed=0
        )
    else:
        result = alarm_summary(calibration, assessment, draws=2, seed=0)
    # With seed 0 the first calibration draw selects the one-family group twice;
    # the second selects the 19-family group twice, after the assessment draw.
    intervals = result["intervals"]
    assert intervals.finite_draws.eq(1).all()
    assert intervals.unavailable_threshold_draws.eq(1).all()
    assert intervals.status.eq("undefined_bootstrap_draws").all()
    assert intervals[["lower", "upper"]].isna().all().all()
    assert result["per_family"].threshold.eq(0.2).all()
    assert result["per_family"].alarm.eq(result["per_family"].mechanism.eq("B")).all()
