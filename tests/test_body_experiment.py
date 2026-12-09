"""Read bounds and persisted paired-plan oracles for experiment orchestration."""

from pathlib import Path
import pickle
import runpy
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hedging.samples import SamplePlan
from hedging.simulation.methods.fixed_market import FrozenStockLaw, JumpLaw, ScoreVol


class Marks:
    def draw(self, kind, count, rng):
        amplitude, half = {"B": (0.2, 30.0), "O": (4.0, 0.5), "V": (2.0, 5.0)}[kind]
        return np.array([amplitude]), np.array([half]), np.array([1])


@pytest.fixture
def helper(monkeypatch):
    directory = Path(__file__).parents[1] / "notebooks"
    for name in ("fullstack_experiment",):
        module = ModuleType(name)
        module.__dict__.update(runpy.run_path(str(directory / f"{name}.py")))
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(**runpy.run_path(str(directory / "body_experiment.py")))


def test_training_loader_cannot_expand_to_the_supplied_2011_market(
    helper, monkeypatch, tmp_path
):
    market = pd.Series(
        [0.01, 0.02, 0.03],
        index=pd.to_datetime(["2006-01-03", "2009-12-31", "2011-12-30"]),
    )
    calls = []

    def read(path, *, columns, filters):
        calls.append(filters)
        assert columns == ["permno", "dlycaldt"]
        return pd.DataFrame(
            {"permno": [84398], "dlycaldt": [pd.Timestamp("2005-12-30")]}
        )

    def load(directory, *, calendar, rf_unit):
        assert list(calendar.sessions) == list(market.index[:2])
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

    def reference(
        history, settings, *, residual_selection, update_selection, start, end
    ):
        assert settings.half_life == 126 and settings.min_observations == 126
        assert start == market.index[0] and end == market.index[1]
        assert residual_selection == update_selection
        assert (
            not residual_selection.stock_terminal
            and not residual_selection.stock_unknown
        )
        return SimpleNamespace(
            rows=pd.DataFrame(
                {
                    "series_id": [1, 1],
                    "session": market.index[:2],
                    "residual": [0.01, -0.01],
                }
            )
        )

    monkeypatch.setattr(pd, "read_parquet", read)
    monkeypatch.setitem(
        helper.load_training_residuals.__globals__, "load_study_observations", load
    )
    monkeypatch.setitem(
        helper.load_training_residuals.__globals__, "estimate_reference", reference
    )
    verified = {
        "manifest": {
            "reference": {
                "half_life": 126,
                "min_observations": 126,
                "shrinkage": 0.14451885140363288,
            }
        }
    }
    residuals, used, audit = helper.load_training_residuals(
        tmp_path, market, verified, tmp_path
    )
    assert residuals.index.max().year == used.index.max().year == 2009
    assert audit["stocks"] == 500
    assert str(calls[0][1][2]) == "2006-01-01"


def test_matched_cache_can_rebuild_both_plans_without_pickling_mapping_proxies(
    helper, tmp_path
):
    dates = pd.bdate_range("2006-01-03", "2011-12-30")
    market = pd.Series(0.008 * np.cos(np.arange(len(dates)) / 5), index=dates)
    training = market.loc["2006":"2009"]
    residuals = pd.DataFrame(
        {1: 0.01 * np.sin(np.arange(len(training))) + 0.002}, index=training.index
    )
    law = FrozenStockLaw(
        "synthetic",
        ScoreVol(0.1, 0.8, 0.08, 0.03, 5.0),
        JumpLaw(
            -2,
            2,
            (0, 0, 0.5),
            (0.00001, 0, 0, 0.6, 0, 0),
            (0, 0, 0),
            (0.1, 0.4, 0, 0),
            (0.2, 0.3, 0, 0),
            (5, 0.8),
        ),
        0.01,
        Marks(),
        0,
        0,
    )
    library = helper.prepare_body_library(residuals, training, law, tmp_path)
    protocol = helper.body_protocol()
    for role in protocol["roles"].values():
        role["requests"] = 2
    anchors = pd.DataFrame(
        {
            "series_id": [1],
            "session": [pd.Timestamp("2009-12-31")],
            "beta_after": [0.9],
            "residual_sd": [0.01],
        }
    )
    requests = sys.modules["fullstack_experiment"].planned_requests(
        anchors, market, protocol
    )
    receipts, plans = helper.generate_matched_families(
        law, library, market, requests, tmp_path, protocol
    )
    assert receipts["A"].status.eq("retained").all()
    assert receipts["A"][["family_id", "role", "innovation_group_id"]].equals(
        receipts["H"][["family_id", "role", "innovation_group_id"]]
    )
    assert plans["A"].plan_id != plans["H"].plan_id
    for env in ("A", "H"):
        with (tmp_path / env / "sample-plan-construction.pkl").open("rb") as stream:
            rebuilt = SamplePlan(**pickle.load(stream))
        assert rebuilt.plan_id == plans[env].plan_id
        assert set(rebuilt.family_splits.values()) == set(protocol["roles"])
        assert len(list((tmp_path / env / "families").glob("*.pkl"))) == 8
