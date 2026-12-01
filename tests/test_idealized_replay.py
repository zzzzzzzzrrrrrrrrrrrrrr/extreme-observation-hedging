import numpy as np
import pandas as pd
import pytest

from hedging.domain import TradingCalendar
from hedging.strategy import replay_returns
from hedging.strategy.accounting import ReplayPolicy


def test_nontrading_expiry_and_unknown_terminal_use_actual_prior_coefficient():
    clock = TradingCalendar([10, 20, 30, 40, 50, 60, 70])
    dates = clock.sessions
    facts = pd.DataFrame(
        dict(
            series_id="stock",
            hedge_id="hedge",
            source_id="observed",
            session=dates,
            stock_excess=[0.10, 0.02, 0.03, 0.05, np.nan, np.nan, np.nan],
            hedge_excess=[0.02] * 7,
            stock_tradable=[True, True, False, True, False, False, False],
            hedge_tradable=True,
            stock_exit=[False] * 4 + [True, False, False],
            settlement=[False] * 5 + [True, False],
        )
    )
    signals = pd.DataFrame(
        dict(
            series_id="stock",
            hedge_id="hedge",
            source_id="observed",
            clock_id=clock.clock_id,
            method_id="M",
            strategy_id="M-25",
            signal_session=dates[:4],
            execution_session=dates[1:5],
            target_session=dates[2:6],
            target_ratio=[0.7, 1.5, 0.9, 0.3],
            band=0.25,
            limit_low=-1.0,
            limit_high=2.0,
            status="available",
        )
    )
    policy = ReplayPolicy(
        100, 100, (-1, 2), 2, 2, "after_settlement", initial_ratio=0.5
    )
    options = dict(
        series_id="stock",
        hedge_id="hedge",
        strategy_id="M-25",
        policy=policy,
        expected_signals=dates[:4],
    )
    rows = replay_returns(clock, facts, signals, **options).set_index("session")
    assert rows.loc[20, "gross_excess_return"] == pytest.approx(0.02 - 0.5 * 0.02)
    assert rows.loc[30, "ending_hedge_exposure"] == 0.5
    assert rows.loc[40, "gross_excess_return"] == pytest.approx(0.05 - 0.5 * 0.02)
    assert rows.loc[40, "ending_hedge_exposure"] == pytest.approx(0.9)
    assert rows.loc[50, "status"] == "missing_return" and pd.isna(
        rows.loc[50, "gross_excess_return"]
    )
    assert rows.loc[60, "gross_excess_return"] == pytest.approx(-0.9 * 0.02)
    np.testing.assert_allclose(rows.hedge_turnover_proxy, [50, 0, 0, 40, 0, 90, 0])
    assert rows.loc[70, "status"] == "no_opening_exposure"
    assert not {"fills", "stock_shares", "transaction_cost", "net_pnl"}.intersection(
        rows
    )
    with pytest.raises(ValueError, match="planned instruction"):
        replay_returns(clock, facts, signals.drop(index=1), **options)
