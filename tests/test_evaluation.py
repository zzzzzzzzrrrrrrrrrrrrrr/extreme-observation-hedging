"""Economic hand checks using independent schedules, prices are unnecessary here."""

import numpy as np
import pandas as pd
import pytest

from hedging.domain import TradingCalendar
from hedging.evaluation import (
    aggregate_account_risk,
    calendar_block_interval,
    evaluate_beta_forecasts,
    evaluate_replays,
    expected_event_keys,
    expected_sessions,
    family_interval,
    hedge_effectiveness,
    paired_event_losses,
    reconcile,
    revision_loss_units,
    score_revisions,
    select_events,
)


def test_same_day_extremes_and_cooldown_use_the_full_market_clock():
    clock = TradingCalendar([10, 11, 15, 19, 21, 30])
    grid = expected_sessions(clock, ["A", "B"], first=10, last=30)
    flags = [
        True,
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        None,
        True,
        False,
        True,
    ]
    features = grid.assign(is_extreme=pd.array(flags, dtype="boolean")).sample(
        frac=1, random_state=7
    )

    def accepted(scope):
        events = select_events(
            grid, features, calendar=clock, cooldown_sessions=2, cooldown_scope=scope
        )
        assert (
            events.loc[
                (events.series_id == "B") & (events.signal_session == 15),
                "event_status",
            ].item()
            == "reference_unavailable"
        )
        return set(
            events.loc[
                events.event_status.eq("accepted"), ["series_id", "signal_session"]
            ].itertuples(index=False, name=None)
        )

    assert accepted("per_stock") == {("A", 10), ("A", 19), ("B", 11), ("B", 30)}
    assert accepted("calendar") == {("A", 10), ("A", 19), ("B", 19)}
    with pytest.raises(ValueError, match="Omitted feature"):
        select_events(
            grid,
            features.iloc[:-1],
            calendar=clock,
            cooldown_sessions=2,
            cooldown_scope="calendar",
        )


@pytest.fixture
def event_fixture():
    clock = TradingCalendar([10, 11, 15, 19, 21, 30, 40, 50, 60])
    grid = expected_sessions(clock, ["A"], first=11, last=11)
    events = select_events(
        grid,
        grid.assign(is_extreme=True),
        calendar=clock,
        cooldown_sessions=6,
        cooldown_scope="per_stock",
    )
    target = pd.DataFrame(
        [
            dict(
                series_id="A",
                signal_session=11,
                prior_signal=10,
                target_session=19,
                prior_target=19,
                old_hedge=1.0,
                target_ratio=2.0,
                status="available",
            )
        ]
    )
    outcomes = pd.DataFrame(
        dict(
            series_id="A",
            session=[19, 21, 30, 40, 50],
            stock_excess=[0.04, 0.08, 0.0, 0.02, -0.04],
            market_excess=[0.02, 0.02, 0.0, 0.01, -0.02],
            status="available",
        )
    )
    return clock, events, target, outcomes


def test_revision_scores_hand_losses_per_horizon_and_retains_common_hold(event_fixture):
    clock, events, target, outcomes = event_fixture
    outcomes = outcomes.astype({"status": "category"})
    args = dict(
        calendar=clock, horizons=(1, 5), split_end=50, window_admission="by_horizon"
    )
    actual = score_revisions(events, target, outcomes, **args)
    assert actual.first_score_session.tolist() == [19, 19]
    assert actual.last_score_session.tolist() == [19, 50]
    np.testing.assert_allclose(actual.hedged_mse, [0.0, 0.00032], atol=1e-14)
    np.testing.assert_allclose(actual.hold_mse, [0.0004, 0.0009], atol=1e-14)
    hold = score_revisions(events, target.assign(target_ratio=1.0), outcomes, **args)
    evaluated = paired_event_losses(
        expected_event_keys(events, [1, 5]),
        {"revise": actual, "hold": hold},
        weighting="equal_event",
        horizon_weights={1: 1, 5: 3},
        allowed_exclusions=set(),
    )
    assert evaluated.combined.set_index("method").loc[
        "revise", "loss_difference"
    ] == pytest.approx(-(0.0004 + 3 * 0.00058) / 4)

    # Two events share one date. Equal-date weighting gives both dates one vote.
    paired = pd.DataFrame(
        dict(
            method="revise",
            scoring_horizon=1,
            signal_session=[11, 11, 15],
            loss=[1, 9, 11],
        )
    )
    assert (
        revision_loss_units(paired, ["loss"], weighting="equal_event").loss.mean() == 7
    )
    assert (
        revision_loss_units(paired, ["loss"], weighting="equal_date").loss.mean() == 8
    )

    with pytest.raises(ValueError, match="one nonnegative weight"):
        paired_event_losses(
            expected_event_keys(events, [1, 5]),
            {"revise": actual},
            weighting="equal_event",
            horizon_weights=pd.Series([1, 1, 1], index=[1, 1, 5]),
            allowed_exclusions=set(),
        )
    unavailable = score_revisions(
        events,
        target.assign(target_ratio=np.nan, status="missing_prior_forecast"),
        outcomes,
        **args,
    )
    np.testing.assert_allclose(unavailable.hold_mse, actual.hold_mse)
    report = paired_event_losses(
        expected_event_keys(events, [1, 5]),
        {"revise": unavailable, "hold": hold},
        weighting="equal_event",
        allowed_exclusions={"missing_prior_forecast"},
    )
    assert report.summary.paired_events.eq(0).all()
    with pytest.raises(ValueError, match="exactly t"):
        score_revisions(events, target.assign(prior_target=21), outcomes, **args)
    with pytest.raises(ValueError, match="Omitted realized outcome"):
        score_revisions(events, target, outcomes.iloc[:-1], **args)


def test_window_admission_counts_suspended_and_boundary_records(event_fixture):
    clock, events, target, outcomes = event_fixture
    base = dict(calendar=clock, horizons=(1, 5), split_end=40)
    # The missing final row lies outside the permitted split and may not be read.
    local = score_revisions(
        events, target, outcomes.iloc[:-1], window_admission="by_horizon", **base
    )
    common = score_revisions(
        events, target, outcomes.iloc[:-1], window_admission="common_longest", **base
    )
    assert local.status.tolist() == ["available", "outside_window"]
    assert common.status.tolist() == ["outside_window", "outside_window"]
    outcomes.loc[outcomes.session.eq(30), "status"] = "suspended"
    common = score_revisions(
        events,
        target,
        outcomes,
        horizons=(1, 5),
        calendar=clock,
        split_end=50,
        window_admission="common_longest",
    )
    assert common.status.tolist() == ["suspended", "suspended"]
    assert common.hedged_mse.isna().all()


def test_missing_from_every_delivery_is_detected_before_any_summary():
    clock = TradingCalendar([10, 11])
    expected = expected_sessions(clock, ["A", "B"], first=10, last=11)
    delivered = expected.iloc[:-1].assign(status=["available", "suspended", "bad_feed"])
    mapping = {"a": delivered, "b": delivered}
    audit = reconcile(
        expected,
        mapping,
        keys=["series_id", "session"],
        allowed_exclusions={"suspended"},
    )
    for _, records in audit.groupby("method"):
        assert records.coverage.tolist() == [
            "available",
            "excluded",
            "unexpected_missing",
            "omitted",
        ]
    with pytest.raises(ValueError, match="unexpected_missing|omitted"):
        evaluate_replays(
            expected, mapping, allowed_exclusions={"suspended"}, tail_probability=0.1
        )
    with pytest.raises(ValueError, match="unexpected keys"):
        reconcile(
            expected,
            {"a": delivered.assign(series_id=delivered.series_id.replace({"B": "C"}))},
            keys=["series_id", "session"],
            allowed_exclusions=set(),
        )


def test_date_first_risk_and_account_cash_have_separate_coverage():
    clock = TradingCalendar([10, 11, 15])
    expected = expected_sessions(clock, ["A", "B"], first=10, last=15)
    rows = expected.assign(
        source_id="synthetic-v1",
        market_source_id="synthetic-market-v1",
        hedge_id="SPY",
        initial_cash=100.0,
        initial_ratio=0.0,
        limit_low=-2.0,
        limit_high=2.0,
        stock_cost_bps=0.0,
        hedge_cost_bps=0.0,
        exit_hedge="first_tradable_close",
        claim_rf="unspecified",
        capability="share_and_cash",
        status=[
            "no_opening_exposure",
            "available",
            "available",
            "no_opening_exposure",
            "available",
            "missing_mark",
        ],
        gross_excess_return=[np.nan, 0.2, 0.3, np.nan, 0, np.nan],
        unhedged_excess_return=[np.nan, 0.4, 0.4, np.nan, 0.2, np.nan],
        notional=100.0,
        turnover=[100, 0, 2, 100, 0, 0],
        transaction_cost=[2.0, 0, 1.0, 3.0, 0, 0],
        financing=0.0,
        gross_pnl=[0, 20, 30, 0, 0, np.nan],
        net_pnl=[-2, 20, 29, -3, 0, np.nan],
    )
    other = rows.assign(gross_excess_return=rows.gross_excess_return * 0)
    groups = pd.DataFrame({"size": ["small", "unknown"]}, index=["A", "B"])
    res = evaluate_replays(
        expected,
        {"candidate": rows, "hedged": other},
        tail_probability=0.5,
        allowed_exclusions={"no_opening_exposure", "missing_mark"},
        stock_groups=groups,
    )
    summary = res.summary.set_index("method").loc["candidate"]
    # On 11 there are two stocks, on 15 only A. A flat stock-day average would be .04333...
    assert summary.gross_mse == pytest.approx(0.055)
    assert summary.unhedged_mse == pytest.approx(0.13)
    assert summary.hedge_effectiveness == pytest.approx(1 - 0.055 / 0.13)
    assert (
        hedge_effectiveness(pd.Series([0.055, 0.0]), pd.Series([0.0, np.nan]))
        .isna()
        .all()
    )
    assert (summary.paired_dates, summary.paired_stock_sessions) == (2, 3)
    # Deliver each stock separately, exactly as the empirical replay does.
    per_stock = []
    for sid, schedule in expected.groupby("series_id"):
        book = evaluate_replays(
            schedule,
            {
                name: frame.loc[frame.series_id.eq(sid)]
                for name, frame in {"candidate": rows, "hedged": other}.items()
            },
            tail_probability=0.5,
            allowed_exclusions={"no_opening_exposure", "missing_mark"},
        )
        per_stock.append(book.daily.assign(series_id=sid))
    accounts = pd.concat(per_stock, ignore_index=True)
    daily, risk = aggregate_account_risk(accounts)
    pd.testing.assert_frame_equal(daily, res.daily)
    pd.testing.assert_frame_equal(risk, res.summary.set_index("method")[risk.columns])
    categories = accounts.method.astype("category").cat.add_categories(["unused"])
    by_date, by_method = aggregate_account_risk(accounts.assign(method=categories))
    assert set(by_date.method) == set(by_method.index) == set(accounts.method)
    # The two squared losses determine the difference even for independently supplied rows.
    single = (
        accounts.loc[accounts.paired_stocks.eq(1)]
        .iloc[:1]
        .assign(gross_mse=1.0, unhedged_mse=4.0, loss_difference=3.0)
    )
    corrected_daily, corrected_risk = aggregate_account_risk(single)
    assert corrected_daily.loss_difference.item() == -3.0
    assert corrected_risk.loss_difference.item() == -3.0
    assert corrected_risk.hedge_effectiveness.item() == 0.75
    assert single.loss_difference.item() == 3.0
    with pytest.raises(ValueError, match="paired stock-days"):
        aggregate_account_risk(accounts.iloc[1:])
    assert (
        summary.transaction_cost,
        summary.transaction_cost_bps,
        summary.turnover,
    ) == (6, 300, 202)
    assert np.isnan(summary.net_pnl) and summary.net_pnl_known_sessions == 5
    assert res.daily.query("session == 10").gross_mse.isna().all()
    stock = res.stocks.set_index(["method", "series_id"]).loc["candidate", "A"]
    assert (
        stock.mean_return,
        stock.return_variance,
        stock.mean_tail_loss,
    ) == pytest.approx((0.25, 0.005, -0.2))
    group = res.groups.query("method == 'candidate'").set_index("group")
    assert group.loc["small", "gross_mse"] == pytest.approx(0.065)
    assert group.loc["unknown", "paired_stock_sessions"] == 1
    secondary = evaluate_replays(
        expected,
        {"candidate": rows},
        tail_probability=0.5,
        allowed_exclusions={"no_opening_exposure", "missing_mark"},
        stock_weights={"A": 1, "B": 3},
    )
    assert secondary.summary.gross_mse.item() == pytest.approx((0.01 + 0.09) / 2)


@pytest.mark.parametrize(
    ("gross", "unhedged", "difference"),
    [(-1.0, 4.0, -5.0), (1.0, -4.0, 5.0), (np.inf, 4.0, np.inf)],
    ids=["negative-hedged", "negative-unhedged", "nonfinite"],
)
def test_single_stock_risk_rejects_invalid_squared_losses(gross, unhedged, difference):
    daily = pd.DataFrame(
        {
            "series_id": ["A"],
            "session": [1],
            "method": ["candidate"],
            "paired_stocks": [1],
            "gross_mse": [gross],
            "unhedged_mse": [unhedged],
            "loss_difference": [difference],
        }
    )
    with pytest.raises(ValueError):
        aggregate_account_risk(daily)


def test_known_truth_comparison_remeasures_common_prior_for_each_horizon():
    clock = TradingCalendar([10, 11, 15, 20])
    expected = pd.DataFrame(
        [
            dict(
                source_id="gen",
                clock_id=clock.clock_id,
                series_id=i,
                signal_session=10,
                horizon=h,
                target_session=clock.shift(10, h),
                split="tuning",
                mechanism=s,
                true_beta=2.0,
                truth_status="available",
                base_weight=1.0,
            )
            for i, s in enumerate("NNOVB")
            for h in (2, 3)
        ]
    )
    expected = expected.astype({"truth_status": "string"})
    cols = [
        "source_id",
        "clock_id",
        "series_id",
        "signal_session",
        "horizon",
        "target_session",
    ]
    direct = expected[cols].assign(
        beta_level=expected.series_id.map({0: 3.0, 1: 5.0, 2: 4.0, 3: 2.0, 4: 2.0}),
        status="available",
    )
    direct = direct.astype({"status": "category"})
    state = expected[cols].assign(beta_level=2.0, status="available")
    incomplete = (state.series_id == 1) & (state.horizon == 3)
    state.loc[incomplete, ["beta_level", "status"]] = [np.nan, "missing_expert"]
    args = dict(
        calendar=clock,
        role="tuning",
        target_prior=pd.Series(0.25, index=list("BVON")),
        allowed_exclusions={"missing_expert"},
    )
    results = evaluate_beta_forecasts(
        expected, {"direct": direct, "state": state}, **args
    )
    with pytest.raises(ValueError):
        evaluate_beta_forecasts(
            expected,
            {"state": state.assign(beta_level=state.beta_level.fillna(2.25))},
            **args,
        )
    day = pd.Timestamp("2020-01-01")
    with pytest.raises(ValueError, match="numeric beta_level"):
        evaluate_beta_forecasts(
            expected, {"direct": direct.assign(beta_level=day)}, **args
        )
    with pytest.raises(ValueError, match="numeric true_beta"):
        evaluate_beta_forecasts(
            expected.assign(true_beta=day), {"direct": direct}, **args
        )
    with pytest.raises(ValueError, match="Truth availability"):
        evaluate_beta_forecasts(
            expected.assign(true_beta=np.nan), {"direct": direct}, **args
        )
    direct_mse = results.summary.query("method == 'direct'").set_index("horizon").mse
    assert direct_mse.to_dict() == pytest.approx({2: 2.25, 3: 1.25})
    assert results.summary.query("method == 'state'").mse.eq(0).all()
    assert results.paired.query("method == 'direct' and mechanism == 'N'").groupby(
        "horizon"
    ).comparison_prior.first().to_dict() == pytest.approx({2: 0.4, 3: 0.25})
    with pytest.raises(ValueError, match="numeric masses"):
        evaluate_beta_forecasts(
            expected,
            {"direct": direct},
            **(args | {"target_prior": dict.fromkeys("NOVB", "0.25")}),
        )
    # The historical float64 sum falls just outside the 1e-10 boundary here.
    boundary_prior = {"N": 0.05, "O": 0.2, "V": 0.2, "B": 0.5499999999}
    with pytest.raises(ValueError, match="sum to one"):
        evaluate_beta_forecasts(
            expected, {"direct": direct}, **(args | {"target_prior": boundary_prior})
        )
    with pytest.raises(ValueError, match="different target"):
        evaluate_beta_forecasts(
            expected, {"wrong": direct.assign(target_session=11)}, **args
        )
    with pytest.raises(ValueError, match="common support"):
        evaluate_beta_forecasts(
            expected,
            {
                "broken": state.assign(
                    status=state.status.mask(state.series_id == 4, "missing_expert"),
                    beta_level=state.beta_level.mask(state.series_id == 4),
                )
            },
            **args,
        )


def test_calendar_blocks_preserve_the_paired_draw_and_market_session_gaps():
    clock = TradingCalendar([10, 11, 15, 20, 21])
    df = pd.DataFrame(
        dict(
            session=clock.sessions,
            a=[8.0, 30.0, 9.0, -10.0, 3.0],
            b=[13.0, 35.0, 14.0, -5.0, 8.0],
        )
    )

    def paired_statistic(table):
        # In every sampled block both methods see the same market shocks.
        np.testing.assert_array_equal(table.b - table.a, np.repeat(5.0, len(table)))
        for i in (0, 2):
            assert clock.shift(table.session.iloc[i], 1) == table.session.iloc[i + 1]
        return (table.b - table.a).mean()

    settings = dict(
        calendar=clock,
        first=10,
        last=21,
        statistic=paired_statistic,
        block_length=2,
        draws=25,
        confidence=0.9,
        seed=1,
    )
    interval = calendar_block_interval(df.sample(frac=1, random_state=10), **settings)
    assert (
        interval.estimate,
        interval.lower,
        interval.upper,
        interval.finite_draws,
    ) == (5, 5, 5, 25)
    with pytest.raises(ValueError, match="one row per expected"):
        calendar_block_interval(df.drop(index=2), **settings)
    # A draw may contain only missing returns, which must not silently narrow a CI.
    sparse = df.assign(value=[2.0, np.nan, np.nan, np.nan, np.nan])
    undefined = calendar_block_interval(
        sparse, **dict(settings, statistic=lambda x: x.value.mean(), block_length=1)
    )
    assert (
        undefined.finite_draws < 25
        and np.isnan(undefined.lower)
        and np.isnan(undefined.upper)
    )


def test_family_bootstrap_keeps_shared_innovations_and_all_methods_together():
    panel = pd.DataFrame(
        {
            "shared": ["first", "first", "first", "second", "second", "second"],
            "delta": [1.0, 2.0, -3.0, -2.0, 5.0, -3.0],
        }
    )

    def contrast(table):
        assert table.groupby("shared").delta.sum().eq(0).all()
        return table.delta.sum()

    ci = family_interval(
        panel,
        independent_group="shared",
        statistic=contrast,
        draws=20,
        confidence=0.9,
        seed=3,
    )
    assert (ci.lower, ci.upper) == (0.0, 0.0)


def test_return_only_results_publish_risk_and_the_proxy_and_reject_mixed_books():
    clock = TradingCalendar([1, 2])
    expected = expected_sessions(clock, ["A"], first=1, last=2).assign(
        source_id="historical-v1"
    )
    ideal = expected.assign(
        source_id="historical-v1",
        market_source_id="synthetic-market-v1",
        hedge_id="SPY",
        initial_cash=100.0,
        initial_ratio=0.0,
        limit_low=-2.0,
        limit_high=2.0,
        stock_cost_bps=0.0,
        hedge_cost_bps=0.0,
        exit_hedge="first_tradable_close",
        claim_rf="unspecified",
        capability="idealized_returns",
        status="available",
        gross_excess_return=[0.1, -0.1],
        unhedged_excess_return=[0.2, -0.2],
        hedge_turnover_proxy=[100, 20],
        notional=100.0,
    )
    args = dict(tail_probability=0.1, allowed_exclusions=set())
    summary = evaluate_replays(expected, {"proxy": ideal}, **args).summary.iloc[0]
    assert summary.hedge_effectiveness == pytest.approx(0.75)
    assert summary.hedge_turnover_proxy == 120 and "transaction_cost" not in summary
    share = ideal.assign(
        source_id="historical-v1",
        market_source_id="synthetic-market-v1",
        hedge_id="SPY",
        initial_cash=100.0,
        initial_ratio=0.0,
        limit_low=-2.0,
        limit_high=2.0,
        stock_cost_bps=0.0,
        hedge_cost_bps=0.0,
        exit_hedge="first_tradable_close",
        claim_rf="unspecified",
        capability="share_and_cash",
        transaction_cost=0,
        financing=0,
        turnover=0,
        gross_pnl=0,
        net_pnl=0,
    )
    with pytest.raises(ValueError, match="one common accounting capability"):
        evaluate_replays(expected, {"proxy": ideal, "book": share}, **args)
    with pytest.raises(ValueError, match="missing its declared source_id"):
        evaluate_replays(
            expected, {"unstamped": ideal.drop(columns="source_id")}, **args
        )
    with pytest.raises(ValueError, match="Conflicting source_id"):
        evaluate_replays(
            expected, {"foreign": ideal.assign(source_id="revised")}, **args
        )
    # Simulation artifacts can carry their generating stamp on the whole batch.
    batch = ideal.drop(columns="source_id")
    batch.attrs["generation_id"] = "historical-v1"
    assert evaluate_replays(
        expected, {"batch": batch}, **args
    ).summary.gross_mse.item() == pytest.approx(0.01)


def test_equal_extreme_base_weights_preserve_known_unit_forecast_loss():
    clock = TradingCalendar([1, 2, 3, 4])
    expected = pd.DataFrame(
        {
            "source_id": "gen",
            "clock_id": clock.clock_id,
            "series_id": [1, 2, 3],
            "signal_session": 1,
            "horizon": 2,
            "target_session": 3,
            "split": "tuning",
            "mechanism": "N",
            "true_beta": 1.0,
            "truth_status": "available",
            "base_weight": 1e308,
        }
    )
    cols = [
        "source_id",
        "clock_id",
        "series_id",
        "signal_session",
        "horizon",
        "target_session",
    ]
    outputs = {"m": expected[cols].assign(status="available", beta_level=2.0)}
    kwargs = dict(
        calendar=clock,
        role="tuning",
        target_prior={"N": 1.0, "O": 0.0, "V": 0.0, "B": 0.0},
        allowed_exclusions=set(),
    )
    for scale in (1e308, 1e-308):
        scored = evaluate_beta_forecasts(
            expected.assign(base_weight=scale), outputs, **kwargs
        )
        assert scored.summary.mse.item() == pytest.approx(1)
        assert scored.paired.effective_weight.to_numpy() == pytest.approx([1 / 3] * 3)
    mixed = pd.Series([3 + 4j, 2.0, 2.0], dtype=object)
    with pytest.raises(ValueError):
        evaluate_beta_forecasts(
            expected, {"m": outputs["m"].assign(beta_level=mixed)}, **kwargs
        )
    lost = expected.copy()
    lost.loc[0, ["true_beta", "truth_status"]] = [np.nan, "unclassified_gap"]
    with pytest.raises(ValueError, match="truth status"):
        evaluate_beta_forecasts(lost, outputs, **kwargs)
    lost.loc[0, "truth_status"] = "outside_path"
    result = evaluate_beta_forecasts(
        lost, outputs, allowed_truth_exclusions={"outside_path"}, **kwargs
    )
    assert result.summary.paired_windows.item() == 2 and len(result.coverage) == 3


def test_one_replay_cannot_silently_switch_method_strategy_band_or_hedge():
    clock = TradingCalendar([1, 2])
    grid = expected_sessions(clock, ["A"], first=1, last=2)
    rows = grid.assign(
        initial_cash=100.0,
        initial_ratio=0.0,
        limit_low=-2.0,
        limit_high=2.0,
        stock_cost_bps=0.0,
        hedge_cost_bps=0.0,
        exit_hedge="first_tradable_close",
        claim_rf="unspecified",
        capability="idealized_returns",
        source_id="obs",
        market_source_id="tape",
        hedge_id="SPY",
        method_id="beta-v1",
        band=0.1,
        strategy_id="primary",
        notional=25.0,
        status="available",
        gross_excess_return=0.0,
        unhedged_excess_return=0.01,
        hedge_turnover_proxy=0.0,
    )
    kwargs = dict(tail_probability=0.1, allowed_exclusions=set())
    for col, foreign in (
        ("method_id", "beta-v2"),
        ("strategy_id", "secondary"),
        ("band", 0.5),
        ("hedge_id", "index"),
        ("source_id", "different"),
    ):
        mixed = rows.copy()
        mixed.loc[1, col] = foreign
        with pytest.raises(ValueError, match=col):
            evaluate_replays(grid, {"silent-switch": mixed}, **kwargs)
    with pytest.raises(ValueError, match="market_source_id"):
        evaluate_replays(
            grid, {"a": rows, "b": rows.assign(market_source_id="revised")}, **kwargs
        )
    with pytest.raises(ValueError, match="hedge_id"):
        evaluate_replays(
            grid, {"a": rows, "b": rows.assign(hedge_id="index")}, **kwargs
        )


def test_recovered_settlement_can_identify_total_change_without_imputing_day_losses():
    clock = TradingCalendar([2, 5, 11])
    expected = expected_sessions(clock, ["A"], first=2, last=11)
    result = expected.assign(
        source_id="synthetic-v1",
        market_source_id="synthetic-market-v1",
        hedge_id="SPY",
        initial_cash=100.0,
        initial_ratio=0.0,
        limit_low=-2.0,
        limit_high=2.0,
        stock_cost_bps=0.0,
        hedge_cost_bps=0.0,
        exit_hedge="first_tradable_close",
        claim_rf="unspecified",
        capability="share_and_cash",
        notional=100.0,
        status=["no_opening_exposure", "unknown_settlement", "unknown_settlement"],
        gross_excess_return=np.nan,
        unhedged_excess_return=np.nan,
        gross_pnl=[0.0, np.nan, np.nan],
        net_pnl=[0.0, np.nan, np.nan],
        turnover=[100.0, 0.0, 0.0],
        transaction_cost=0.0,
        financing=0.0,
        beginning_equity=[100.0, 100.0, np.nan],
        equity=[100.0, np.nan, 60.0],
    )
    report = evaluate_replays(
        expected,
        {"book": result.sample(frac=1, random_state=0)},
        allowed_exclusions={"no_opening_exposure", "unknown_settlement"},
        tail_probability=0.1,
    )
    summary = report.summary.iloc[0]
    assert (
        np.isnan(summary.net_pnl)
        and np.isnan(summary.gross_mse)
        and summary.paired_dates == 0
    )
    assert (
        summary.endpoint_equity_change == -40
        and summary.accounts_with_known_endpoint_change == 1
    )


def test_reused_local_generation_id_does_not_authorize_a_foreign_dgp_or_clock():
    clock = TradingCalendar([1, 3, 5, 8])
    expected = pd.DataFrame(
        [
            dict(
                source_id="batch-01",
                dgp_id="gaussian",
                dgp_version="law-v1",
                feature_spec_id="causal-v2",
                clock_id=clock.clock_id,
                series_id="A",
                signal_session=1,
                horizon=2,
                target_session=5,
                split="tuning",
                mechanism="N",
                true_beta=1.0,
                truth_status="available",
                base_weight=1.0,
            )
        ]
    )
    keys = [
        "source_id",
        "clock_id",
        "series_id",
        "signal_session",
        "horizon",
        "target_session",
    ]
    product = expected[keys].assign(status="available", beta_level=1.0)
    product.attrs = {
        "dgp_id": "gaussian",
        "dgp_version": "law-v1",
        "feature_spec_id": "causal-v2",
    }
    args = dict(
        calendar=clock,
        role="tuning",
        target_prior={"N": 1.0, "O": 0.0, "V": 0.0, "B": 0.0},
        allowed_exclusions=set(),
    )
    assert (
        evaluate_beta_forecasts(expected, {"model": product}, **args).summary.mse.item()
        == 0
    )
    for field in ["dgp_id", "dgp_version", "feature_spec_id"]:
        wrong = product.copy()
        wrong.attrs[field] = "another"
        with pytest.raises(ValueError, match=field):
            evaluate_beta_forecasts(expected, {"foreign": wrong}, **args)
    unstamped = product.copy()
    unstamped.attrs.clear()
    with pytest.raises(ValueError, match="missing its declared dgp_id"):
        evaluate_beta_forecasts(expected, {"unstamped": unstamped}, **args)
    wrong = product.assign(clock_id=TradingCalendar([1, 2, 5, 8]).clock_id)
    with pytest.raises(ValueError, match="unexpected keys"):
        evaluate_beta_forecasts(expected, {"alternate-clock": wrong}, **args)


def test_equal_family_bootstrap_does_not_collapse_repeated_families():
    rows = pd.DataFrame(
        {
            "cluster": ["A", "B", "B", "C", "C", "C"],
            "loss": [0.0, 1.0, 1.0, 4.0, 4.0, 4.0],
        }
    )
    duplicate_draws = []

    def equal_family(batch):
        occurrences = batch.groupby("resample_group", sort=False)
        assert occurrences.cluster.nunique().eq(1).all() and len(occurrences) == 3
        means = occurrences.loss.mean()
        if list(sorted(occurrences.cluster.first())) == ["A", "A", "B"]:
            duplicate_draws.append(means.mean())
        return means.mean()

    ci = family_interval(
        rows,
        independent_group="cluster",
        statistic=equal_family,
        draws=80,
        confidence=0.9,
        seed=9,
    )
    assert ci.estimate == pytest.approx(5 / 3)
    assert duplicate_draws and duplicate_draws == pytest.approx(
        [1 / 3] * len(duplicate_draws)
    )


def test_paired_accounts_require_same_declared_economic_protocol():
    clock = TradingCalendar([1, 2])
    grid = expected_sessions(clock, ["A"], first=1, last=2)
    a = grid.assign(
        source_id="synthetic-v1",
        market_source_id="synthetic-market-v1",
        hedge_id="SPY",
        capability="share_and_cash",
        notional=100,
        initial_cash=100.0,
        initial_ratio=0.5,
        limit_low=-1.0,
        limit_high=2.0,
        stock_cost_bps=1.0,
        hedge_cost_bps=3.0,
        exit_hedge="first_tradable_close",
        claim_rf="unspecified",
        status="available",
        gross_excess_return=0.0,
        unhedged_excess_return=0.01,
        turnover=0.0,
        transaction_cost=0.0,
        financing=0.0,
        gross_pnl=0.0,
        net_pnl=0.0,
        band=0.0,
        target_ratio=0.5,
    )
    b = a.assign(band=0.1, target_ratio=0.6)
    args = dict(tail_probability=0.1, allowed_exclusions=set())
    assert (
        evaluate_replays(grid, {"a": a, "b": b}, **args)
        .summary.paired_dates.eq(2)
        .all()
    )
    for column, other in (
        ("stock_cost_bps", 0.0),
        ("hedge_cost_bps", 4.0),
        ("initial_cash", 0.0),
        ("initial_ratio", 0.75),
        ("limit_low", -2.0),
        ("limit_high", 1.0),
        ("notional", 120.0),
        ("exit_hedge", "after_settlement"),
        ("claim_rf", "shares_and_claims"),
    ):
        with pytest.raises(ValueError, match=column):
            evaluate_replays(grid, {"a": a, "b": b.assign(**{column: other})}, **args)
    with pytest.raises(ValueError, match="exit_hedge"):
        evaluate_replays(grid, {"a": a, "b": b.drop(columns="exit_hedge")}, **args)
    for field in (
        "source_id",
        "market_source_id",
        "clock_id",
        "hedge_id",
        "initial_cash",
        "initial_ratio",
        "limit_low",
        "limit_high",
        "stock_cost_bps",
        "hedge_cost_bps",
        "exit_hedge",
        "claim_rf",
    ):
        omitted = a.drop(columns=field)
        with pytest.raises(ValueError, match=field):
            evaluate_replays(grid, {"a": omitted, "b": omitted}, **args)
    missing = a.assign(claim_rf=None)
    with pytest.raises(ValueError, match="claim_rf"):
        evaluate_replays(grid, {"a": missing, "b": missing}, **args)


def test_revision_method_identity_survives_scoring_and_pairing(event_fixture):
    clock, _, target, outcomes = event_fixture
    grid = expected_sessions(clock, ["A"], first=11, last=15)
    events = select_events(
        grid,
        grid.assign(is_extreme=True),
        calendar=clock,
        cooldown_sessions=0,
        cooldown_scope="per_stock",
    )
    revisions = pd.concat(
        [
            target,
            target.assign(
                signal_session=15, prior_signal=11, target_session=21, prior_target=21
            ),
        ],
        ignore_index=True,
    ).assign(method_id="state-fit-v1")
    settings = dict(
        calendar=clock, horizons=(1,), split_end=50, window_admission="by_horizon"
    )
    for foreign in ("direct-fit", None):
        mixed = revisions.copy()
        mixed.loc[1, "method_id"] = foreign
        with pytest.raises(ValueError, match="method_id"):
            score_revisions(events, mixed, outcomes, **settings)
    scored = score_revisions(events, revisions, outcomes, **settings)
    assert scored.method_id.tolist() == ["state-fit-v1", "state-fit-v1"]
    protocol = expected_event_keys(events, [1])
    paired = paired_event_losses(
        protocol,
        {"published comparison": scored},
        weighting="equal_event",
        allowed_exclusions=set(),
    )
    assert paired.summary.method_id.item() == "state-fit-v1"
    for foreign in ("direct-fit", None):
        mixed = scored.copy()
        mixed.attrs.clear()
        mixed.loc[1, "method_id"] = foreign
        with pytest.raises(ValueError, match="method_id"):
            paired_event_losses(
                protocol,
                {"published comparison": mixed},
                weighting="equal_event",
                allowed_exclusions=set(),
            )
