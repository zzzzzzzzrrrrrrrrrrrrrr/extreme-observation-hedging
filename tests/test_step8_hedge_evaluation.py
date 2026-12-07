"""Cross-check the notebook's batched return accounting and aligned revision targets."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from hedging.domain import TradingCalendar
from hedging.strategy import replay_returns
from hedging.strategy.accounting import ReplayPolicy
from hedging.strategy.step8_return_replay import replay_development_panel


path = Path(__file__).resolve().parents[1] / "notebooks/step8_hedge_evaluation.py"
spec = importlib.util.spec_from_file_location("step8_evaluation_test", path)
evaluation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = evaluation
spec.loader.exec_module(evaluation)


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
    private = replay_development_panel(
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
    p = evaluation.Panel(f, "session", ["series_id"])
    r, c = evaluation._event_data(p, ["method"], 0.3)
    a = r.set_index(["signal_session", "horizon"]).loc[(f.session[2], 1)]
    # Both raw levels exceed the position ceiling, but their *difference* is one.
    # Common h0=0.5 therefore becomes 1.5, starting at return ending on day 4.
    assert a.mse == pytest.approx((0.4 - 1.5 * 0.1) ** 2)
    assert a.hold_mse == pytest.approx((0.4 - 0.5 * 0.1) ** 2)
    assert set(r.signal_session) == set(f.loc[[2, 9], "session"])
    assert c.query("status=='outside_window'").events.sum() == 1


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
        pd.DataFrame(rows), ["m"], energy_cut=0.1, draws=19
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
        f,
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
        frame,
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
    other = frame.iloc[:2].copy()
    other["slow_a_h3"], other["slow_b_h3"] = 0.4, 1.4
    applied = evaluation.apply_matched_slow(other, tables["real_slow_turnover"])
    np.testing.assert_allclose(applied.turnover_matched_ew_h3, 0.9)
