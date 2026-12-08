"""Check the development experiment's executions, revision targets, and inference."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from hedging.domain import TradingCalendar
from hedging.models import Forecasts, ReferenceInputs
from hedging.models.api import forecast_grid
from hedging.strategy import replay_returns
from hedging.strategy.accounting import ReplayPolicy


path = Path(__file__).resolve().parents[1] / "notebooks/step8_hedge_evaluation.py"
spec = importlib.util.spec_from_file_location("step8_evaluation_test", path)
evaluation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = evaluation
spec.loader.exec_module(evaluation)


def public_test_tape(frame, methods):
    """Publish explicit toy forecasts on the same clock as the fixture returns."""
    frame = frame.copy()
    if "relative_day" in frame:
        frame["session"] = frame.relative_day
        frame["series_id"] = list(
            map(str, zip(frame.family_id, frame.mechanism, frame.variant, strict=True))
        )
        frame = frame.assign(
            stock_can_trade=True, market_can_trade=True, is_terminal=False
        )
    clock = TradingCalendar(pd.Index(frame.session.unique()).sort_values())
    forecasts = {}
    reference = frame[["series_id", "session", "beta_before"]].assign(beta_after=0.0)
    inputs = ReferenceInputs(
        reference, clock, "synthetic-fixture", "given-fixture", market_id="toy"
    )
    for method in methods:
        rows = forecast_grid(inputs)
        for h in (2, 3):
            mask = rows.horizon.eq(h) & rows.target_session.notna()
            expected = pd.MultiIndex.from_frame(
                rows.loc[mask, ["series_id", "signal_session"]]
            )
            levels = frame.set_index(["series_id", "session"])[
                f"{method}_h{h}"
            ].reindex(expected)
            rows.loc[mask, "beta_level"] = levels.to_numpy(dtype=float)
        rows.loc[rows.status.eq("available") & rows.beta_level.isna(), "status"] = (
            "given_missing"
        )
        forecasts[method] = Forecasts(
            inputs,
            None,
            method,
            rows,
            {
                "reference_spec_id": "given-fixture",
                "forecast_rule": "specified synthetic levels",
            },
        )
    return evaluation.attach_public_decisions(frame, forecasts)


def fixture_replay(
    dates, accounts, y, x, stock, hedge, terminal, forecast, *, band=0.0, fraction=1.0
):
    assert len(accounts) == 1
    tape = public_test_tape(
        pd.DataFrame(
            dict(
                series_id=accounts[0],
                session=dates,
                beta_before=0.0,
                method_h2=forecast[:, 0],
                method_h3=np.nan,
            )
        ),
        ["method"],
    )
    return evaluation.replay_panel(
        TradingCalendar(dates),
        accounts,
        y,
        x,
        stock,
        hedge,
        terminal,
        [evaluation._instructions(tape, "method", band=band)],
        fraction=fraction,
    )


def test_batched_execution_matches_public_replay_including_missed_orders_and_exit():
    dates = pd.bdate_range("2011-01-03", periods=10)
    market = np.array([0.00, 0.015, -0.021, 0.032, 0.01, 0.1, -0.04, 0.019, 0.03, 0.02])
    observed = np.array(
        [0.05, 0.04, 0.06, 0.10, 0.13, 0.09, np.nan, np.nan, np.nan, np.nan]
    )
    stock = np.array([True, True, True, False, True, True, False, False, False, False])
    hedge = np.ones(10, bool)
    hedge[6] = False
    terminal = np.zeros(10, bool)
    terminal[6] = True
    clock = TradingCalendar(dates)
    forecast = np.array([1.1, 0.65, -1.0, 0.25, 0.5, np.nan, 2.0, 1.5, np.nan, np.nan])
    signals = pd.DataFrame(
        dict(
            series_id="s",
            hedge_id="x",
            source_id="src",
            clock_id=clock.clock_id,
            method_id="m",
            strategy_id="s-m",
            signal_session=dates[:-2],
            execution_session=dates[1:-1],
            target_session=dates[2:],
            target_ratio=forecast[:-2],
            band=0.1,
            limit_low=-1.0,
            limit_high=2.0,
            status=np.where(
                np.isfinite(forecast[:-2]), "available", "missing_features"
            ),
        )
    )
    facts = pd.DataFrame(
        dict(
            series_id="s",
            hedge_id="x",
            source_id="src",
            session=dates,
            stock_excess=observed,
            hedge_excess=market,
            stock_tradable=stock,
            hedge_tradable=hedge,
            stock_exit=terminal,
            settlement=False,
        )
    )
    policy = ReplayPolicy(
        1.0, 1.0, (-1, 2), 0.0, 0.0, "first_tradable_close", initial_ratio=1.0
    )
    public = replay_returns(
        clock,
        facts,
        signals,
        series_id="s",
        hedge_id="x",
        strategy_id="s-m",
        policy=policy,
        expected_signals=dates[:-2],
        liquidation_session=dates[-1],
    )
    private = fixture_replay(
        dates,
        ["s"],
        *[a[:, None] for a in (observed, market, stock, hedge, terminal, forecast)],
        band=0.1,
    )
    for a, b in [
        (private.gross, "gross_excess_return"),
        (private.unhedged, "unhedged_excess_return"),
        (private.opening, "beginning_hedge_exposure"),
        (private.turnover, "hedge_turnover_proxy"),
    ]:
        np.testing.assert_allclose(a[:, 0], public[b], equal_nan=True)
    # An in-band boundary at 1.1 and an instruction at a suspended close both expire.
    np.testing.assert_allclose(private.opening[[2, 4], 0], [1.0, 0.65])


def test_partial_adjustment_uses_actual_fills_and_settles_the_surviving_hedge():
    dates = pd.bdate_range("2011-01-03", periods=9)
    stock_return = np.array([0.03] * 6 + [np.nan] * 3)
    market_return = np.full(9, 0.02)
    stock_ok = np.array([False, True, True, False, True, True, False, False, False])
    market_ok = np.ones(9, dtype=bool)
    market_ok[6] = False
    terminal = np.zeros(9, dtype=bool)
    terminal[6] = True
    forecast = np.array([-1.0, 3.0, 0.0, -1.0, np.nan, 2.0, 2.0, 2.0, 2.0])

    result = fixture_replay(
        dates,
        ["ID"],
        *[
            column[:, None]
            for column in (
                stock_return,
                market_return,
                stock_ok,
                market_ok,
                terminal,
                forecast,
            )
        ],
        fraction=0.5,
    )
    # Initialize at 1, then move halfway to the capped target of 2. The
    # suspended close expires its zero target, so the next fill uses 1.5.
    np.testing.assert_allclose(
        result.opening[:, 0], [0, 0, 1, 1.5, 1.5, 0.25, 0.25, 0.25, 0]
    )
    np.testing.assert_allclose(
        result.turnover[:, 0], [0, 1, 0.5, 0, 1.25, 0, 0, 0.25, 0]
    )
    # The terminal loss is unknown. On the following close only the hedge
    # has opening exposure, so it incurs -0.25 * 0.02 before liquidation.
    np.testing.assert_allclose(
        result.gross[:, 0],
        [np.nan, np.nan, 0.01, 0, 0, 0.025, np.nan, -0.005, np.nan],
        atol=1e-15,
        equal_nan=True,
    )


def test_partial_instruction_at_signal_close_is_independent_of_tomorrows_tradability(
    monkeypatch,
):
    dates = pd.bdate_range("2010-01-04", periods=7)
    returns = np.zeros(len(dates))
    market_open = np.ones(len(dates), dtype=bool)
    terminal = np.zeros(len(dates), dtype=bool)
    forecast = np.array([1.0, 1.0, 2.0, 1.0, 1.0, np.nan, np.nan])
    signal = dates[2]
    deliveries = []

    def record_delivery(calendar, facts, instructions, **settings):
        # Copy the order as actually delivered; the preliminary replay can
        # receive a different policy's instructions on this same market tape.
        deliveries.append(
            instructions.set_index("signal_session").loc[signal, "target_ratio"]
        )
        return replay_returns(calendar, facts, instructions, **settings)

    monkeypatch.setattr(evaluation, "replay_returns", record_delivery)
    for can_fill in (True, False):
        stock_open = market_open.copy()
        stock_open[3] = can_fill
        deliveries.clear()
        result = fixture_replay(
            dates,
            ["ID"],
            *[
                column[:, None]
                for column in (
                    returns,
                    returns,
                    stock_open,
                    market_open,
                    terminal,
                    forecast,
                )
            ],
            fraction=0.5,
        )
        assert deliveries[-1] == pytest.approx(1.5)
        assert result.turnover[3, 0] == pytest.approx(0.5 if can_fill else 0.0)


def _stock_frame(n):
    frame = pd.DataFrame(
        dict(
            series_id="ID",
            session=pd.bdate_range("2011-01-03", periods=n),
            size_quintile=3,
            market_energy_5=0.5,
            stock_excess=0.2,
            market_excess=0.1,
            beta_before=0.5,
            stock_can_trade=True,
            market_can_trade=True,
            paired_return_available=True,
            is_terminal=False,
            is_extreme=False,
            method_h2=0.5,
            method_h3=0.5,
        )
    )
    return frame


def test_revisions_share_the_target_and_old_position_with_six_session_cooldown():
    f = _stock_frame(14)
    f.loc[[2, 7, 9], "is_extreme"] = True
    f.loc[1, "method_h3"] = 2.4
    f.loc[2, "method_h2"] = 3.4
    f.loc[4, "stock_excess"] = 0.4
    p = evaluation.Panel(public_test_tape(f, ["method"]), "session", ["series_id"])
    r, c = evaluation._event_data(p, ["method"], 0.3)
    a = r.set_index(["signal_session", "horizon"]).loc[(f.session[2], 1)]
    # Both raw levels exceed the position ceiling, but their *difference* is one.
    # Common h0=0.5 therefore becomes 1.5, starting at return ending on day 4.
    assert a.mse == pytest.approx((0.4 - 1.5 * 0.1) ** 2)
    assert a.hold_mse == pytest.approx((0.4 - 0.5 * 0.1) ** 2)
    assert set(r.signal_session) == set(f.loc[[2, 9], "session"])
    assert c.query("status=='outside_window'").events.sum() == 1


def test_sparse_event_dates_keep_the_estimate_but_no_partial_bootstrap_interval():
    frame = _stock_frame(12)
    frame.loc[2, ["is_extreme", "method_h2"]] = [True, 1.5]
    tables = evaluation.evaluate_real(
        public_test_tape(frame, ["method"]),
        ["method"],
        primary="method",
        energy_cut=0.4,
        band_quantiles=(),
        partial_fraction=None,
        block_length=2,
        draws=50,
        seed=17,
    )
    row = (
        tables["real_event_summary"].query("stratum == 'all' and horizon == 1").iloc[0]
    )
    assert row.events == row.dates == 1
    assert row.delta_mse == pytest.approx(0.05**2 - 0.15**2)
    # Some resampled date blocks contain no event. Conditioning the interval
    # on the remaining draws would spuriously report a zero-width interval.
    assert pd.isna(row.lower95) and pd.isna(row.upper95)


def test_sequential_contrast_pairs_stock_dates_after_a_hedge_survives_stock_exit():
    frame = _stock_frame(9)
    frame["stock_excess"] = frame["market_excess"] = 0.0
    frame.loc[3, ["market_excess", "stock_excess"]] = 0.4
    frame.loc[2, "market_can_trade"] = False
    frame["primary_h2"] = frame["primary_h3"] = 1.0
    frame["method_h2"] = frame["method_h3"] = 1.0
    departing = frame.assign(series_id="delists", method_h2=0.0, method_h3=0.0)
    departing.loc[2, "is_terminal"] = True
    departing.loc[2:, "stock_can_trade"] = False
    departing.loc[3:, "stock_excess"] = np.nan
    departing.loc[3:, "paired_return_available"] = False
    real = pd.concat([departing, frame], ignore_index=True)
    tables = evaluation.evaluate_real(
        public_test_tape(real, ["primary", "method"]),
        ["primary", "method"],
        primary="primary",
        energy_cut=0.3,
        band_quantiles=(),
        partial_fraction=None,
        draws=12,
        block_length=2,
    )
    row = (
        tables["real_contrasts"]
        .query("method == 'method' and stratum == 'all'")
        .iloc[0]
    )
    # On session 3, the departing stock carries only primary's stranded hedge.
    # The other policy is flat. The surviving stock has zero loss under both.
    assert row.paired_mean_delta_mse == pytest.approx(0.0)


def test_paired_shock_attribution_uses_sibling_n_even_when_initial_estimation_is_wrong():
    rows = []
    for kind in ("N", "B", "O", "V"):
        for t in range(-1, 28):
            beta = 1.8 if t >= 0 and kind == "B" else 1.0
            stock = beta * 0.05 + (0.5 if kind == "O" and t == 0 else 0.0)
            rows.append(
                dict(
                    family_id="f",
                    stock_id=17,
                    variant="ordinary",
                    mechanism=kind,
                    relative_day=t,
                    stock_excess=stock,
                    market_excess=0.05,
                    true_beta=beta,
                    beta_before=0.8,
                    market_energy_5=0.2,
                    m_h2=1.1 if t >= 0 else 0.8,
                    m_h3=1.1 if t >= 0 else 0.8,
                )
            )
    results = evaluation.evaluate_simulation(
        public_test_tape(pd.DataFrame(rows), ["m"]), ["m"], energy_cut=0.1, draws=19
    )
    out = results["sim_dynamic"].query("energy=='all'").set_index("mechanism")
    assert out.at["N", "gain_vs_hold"] > 0
    assert out.at["O", "incremental_gain_vs_N"] == pytest.approx(0.0)
    assert out.at["B", "incremental_gain_vs_N"] > 0
    assert out.at["N", "turnover"] == pytest.approx(0.3)


def test_fee_scenarios_include_start_and_liquidation_as_separate_flows():
    f = _stock_frame(12)
    f["method_h2"] = 1.0
    f["stock_excess"] = f.market_excess
    result = evaluation.evaluate_real(
        public_test_tape(f, ["method"]),
        ["method"],
        primary="method",
        energy_cut=0.4,
        partial_fraction=None,
        band_quantiles=(),
        draws=19,
    )
    r = result["real_sequential"].query("stratum=='all'").iloc[0]
    assert r.mse == pytest.approx(0.0)
    assert r.total_turnover == 2
    assert r.mean_net_excess_10bp == pytest.approx(-0.001 * 2 / 12)


def test_turnover_matching_freezes_a_speed_using_development_only():
    frame = _stock_frame(30)
    swing = np.where(np.arange(len(frame)) % 2, 0.2, -0.2)
    for method, amplitude in [("slow_a", 0.2), ("slow_b", 0.8), ("primary", 0.5)]:
        frame[method + "_h2"] = 1 + amplitude * swing
        frame[method + "_h3"] = 1 + amplitude * swing * 0.9
    tables = evaluation.evaluate_real(
        public_test_tape(frame, ["primary", "slow_a", "slow_b"]),
        ["primary"],
        primary="primary",
        slow_methods=["slow_a", "slow_b"],
        energy_cut=0.4,
        draws=9,
        band_quantiles=(),
        partial_fraction=None,
    )
    frozen = tables["real_slow_turnover"].query("selected_on_development").iloc[0]
    assert frozen.target_bracketed and frozen.match_status == "matched"
    assert frozen.faster_weight == pytest.approx(0.5)
    other = public_test_tape(frame, ["primary", "slow_a", "slow_b"])
    other["slow_a_h3"], other["slow_b_h3"] = 0.4, 1.4
    applied = evaluation.apply_matched_slow(other, tables["real_slow_turnover"])
    np.testing.assert_allclose(applied.turnover_matched_ew_h3.iloc[:-3], 0.9)
