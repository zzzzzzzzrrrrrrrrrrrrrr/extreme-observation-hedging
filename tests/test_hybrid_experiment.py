"""Bounded access and observational-mask oracles for the FHS experiment calls."""

from pathlib import Path
import runpy
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hedging.domain import TradingCalendar, prepare_observations


@pytest.fixture
def helper(monkeypatch):
    directory = Path(__file__).parents[1] / "notebooks"
    for name in ("fullstack_experiment", "hybrid_diagnostics"):
        module = ModuleType(name)
        module.__dict__.update(runpy.run_path(str(directory / f"{name}.py")))
        monkeypatch.setitem(__import__("sys").modules, name, module)
    return SimpleNamespace(**runpy.run_path(str(directory / "hybrid_experiment.py")))


def test_nonordered_members_missing_and_unknown_are_masked_before_reference(helper):
    dates = pd.bdate_range("2009-01-02", periods=100)
    calendar = TradingCalendar(dates, previous_session="2008-12-31")
    market = pd.Series(np.sin(np.arange(100)) * 0.01, index=dates)
    market_rows = pd.DataFrame(
        dict(
            session=dates,
            excess_return=market.to_numpy(),
            status="observed",
            available_at=dates,
            is_terminal=False,
        )
    )
    parts = []
    for stock in (30, 10, 20):
        part = market_rows.assign(series_id=stock).copy()
        part["is_terminal"] = pd.array(part.is_terminal, dtype="boolean")
        if stock == 30:
            part.loc[80, ["excess_return", "status"]] = [np.nan, "missing"]
        if stock == 10:
            part.loc[81, "is_terminal"] = pd.NA
        if stock == 20:
            part.loc[99, "is_terminal"] = True
        parts.append(part)
    real = prepare_observations(
        calendar, (30, 10, 20), pd.concat(parts), market_rows, market_id=84398
    )
    values = np.arange(300, dtype=float).reshape(100, 3) / 10000
    actual = helper.synthetic_history(
        calendar, (30, 10, 20), values, real.at_session_closes(), market
    )
    facts = actual.at_session_closes().set_index(["series_id", "session"])
    assert facts.loc[(30, dates[80]), "stock_status"] == "missing"
    assert facts.loc[(10, dates[81]), "stock_status"] == "missing"
    assert facts.loc[(20, dates[99]), "stock_status"] == "missing"
    assert facts.loc[(30, dates[81]), "stock_excess"] == values[81, 0]
    assert facts.loc[(10, dates[80]), "stock_excess"] == values[80, 1]
    ref = helper.reference_rows(actual, helper.REFERENCE).set_index(
        ["series_id", "session"]
    )
    assert np.isnan(ref.loc[(10, dates[81]), "residual"])
    assert (
        ref.loc[(10, dates[81]), "update_count"]
        == ref.loc[(10, dates[80]), "update_count"]
    )
    assert (
        ref.loc[(30, dates[81]), "update_count"]
        == ref.loc[(30, dates[80]), "update_count"] + 1
    )


def test_real_loader_bounds_calendar_and_predecessor_before_io(helper, monkeypatch):
    market = pd.Series(
        [0.01, 0.02, 0.03],
        index=pd.to_datetime(["2006-01-03", "2010-12-31", "2011-12-30"]),
    )
    calls = []

    def parquet(path, *, columns, filters):
        calls.append((columns, filters))
        return pd.DataFrame(
            {"permno": [84398], "dlycaldt": [pd.Timestamp("2005-12-30")]}
        )

    def load(directory, *, calendar, rf_unit):
        assert list(calendar.sessions) == list(market.index[:2])
        assert calendar.previous_session == pd.Timestamp("2005-12-30")
        assert rf_unit == "decimal"
        fake = SimpleNamespace(
            series_ids=range(500),
            market_id=84398,
            calendar=calendar,
            at_session_closes=lambda: pd.DataFrame(
                {"session": calendar.sessions, "market_excess": [0.01, 0.02]}
            ),
        )
        return SimpleNamespace(history=fake)

    monkeypatch.setattr(pd, "read_parquet", parquet)
    monkeypatch.setitem(
        helper.load_background_observations.__globals__, "load_study_observations", load
    )
    _, audit = helper.load_background_observations(Path("/synthetic/study"), market)
    assert audit["last"].startswith("2010-12-31")
    assert len(calls) == 1
    assert {key for key, _, _ in calls[0][1]} == {"dlycaldt", "permno"}
    assert str(calls[0][1][1][2]) == "2006-01-01"
