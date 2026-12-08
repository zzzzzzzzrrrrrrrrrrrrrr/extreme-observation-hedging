"""Independent boundary and delivery checks for the approved experiment calls."""

from pathlib import Path
import pickle
from runpy import run_path

import numpy as np
import pandas as pd

from hedging.domain import TradingCalendar, prepare_observations
from hedging.simulation import SimulationOutput


def _scope():
    return run_path(
        str(Path(__file__).parents[1] / "notebooks/fullstack_experiment.py")
    )


def _inputs():
    dates = pd.bdate_range("2006-01-02", "2011-12-30")
    market = pd.Series(0.01 * np.sin(np.arange(len(dates)) * 0.73), index=dates)
    anchors = pd.DataFrame(
        dict(
            series_id=[101, 202],
            session=pd.to_datetime(["2008-01-31", "2009-12-31"]),
            beta_after=[0.8, 1.2],
            residual_sd=[0.01, 0.02],
        )
    )
    return anchors, market


def test_market_windows_reserve_all_three_targets_at_half_year_boundaries():
    scope = _scope()
    protocol = scope["approved_protocol"]()
    anchors, market = _inputs()
    requests = scope["planned_requests"](anchors, market, protocol)
    assert requests.groupby("role").size().to_dict() == {
        "training": 512,
        "probability_calibration": 512,
        "tuning": 512,
        "final_evaluation": 1024,
    }
    assert requests.family_id.is_unique and requests.seed.is_unique
    for row in requests.itertuples():
        first, last = (
            pd.Timestamp(protocol["roles"][row.role]["first"]),
            pd.Timestamp(protocol["roles"][row.role]["last"]),
        )
        assert first <= row.first_signal <= row.last_signal <= row.last_target <= last
        positions = market.index.get_indexer(
            [row.first_signal, row.last_signal, row.last_target]
        )
        assert tuple(positions - row.market_start) == (252, 273, 276)


def _toy_generator(**settings):
    """Independent observable/truth producer; no fitted law or research input."""

    def generate(*, family_id, path_ids, seed):
        x = settings["market"]
        dates, n = x.index, len(x)
        clock = TradingCalendar(dates, previous_session=settings["previous_session"])
        market = pd.DataFrame(
            dict(
                session=dates,
                excess_return=x.to_numpy(),
                status="observed",
                available_at=dates,
            )
        )
        stocks, truth, lives = [], [], []
        for state in path_ids:
            sid = f"{family_id}/{state}"
            beta = np.full(n, settings["base_beta"])
            if state == "B":
                beta[252:] += 0.2
            returns = beta * x.to_numpy() + 0.004 * np.cos(np.arange(n) * 0.41)
            stocks.append(
                market.assign(series_id=sid, excess_return=returns, is_terminal=False)
            )
            truth.append(
                pd.DataFrame(
                    dict(
                        series_id=sid,
                        session=dates,
                        family_id=family_id,
                        mechanism=state,
                        true_beta=beta,
                        shock_start=np.arange(n) == 252,
                        is_warmup=np.arange(n) < 252,
                    )
                )
            )
            lives.append(
                dict(
                    series_id=sid,
                    family_id=family_id,
                    mechanism=state,
                    first_session=dates[0],
                    first_signal_session=dates[252],
                    last_session=dates[-1],
                    clock_id=clock.clock_id,
                )
            )
        history = prepare_observations(
            clock,
            [r["series_id"] for r in lives],
            pd.concat(stocks),
            market,
            market_id="synthetic",
        )
        return SimulationOutput(
            history,
            pd.concat(truth, ignore_index=True),
            family_id,
            pd.DataFrame(lives),
            family_id,
            dgp_id="synthetic-test",
            dgp_version="v1",
            innovation_group_id=family_id,
        )

    return generate


def test_cached_families_admit_22_days_but_prior_close_is_inference_only(
    tmp_path, monkeypatch
):
    scope = _scope()
    protocol = scope["approved_protocol"]()
    for role in protocol["roles"].values():
        role["requests"] = 1
    anchors, market = _inputs()
    requests = scope["planned_requests"](anchors, market, protocol)
    generate = scope["generate_prepared_families"]
    monkeypatch.setitem(generate.__globals__, "FixedMarketFamily", _toy_generator)
    receipts, plan = generate(None, market, requests, tmp_path, protocol)
    assert receipts.status.eq("retained").all()
    populations = scope["prepare_role_populations"](tmp_path, receipts, plan, protocol)
    for population in populations.values():
        assert len(population.features) == 88
        assert population.targets.beta_available_2.all()
        assert population.targets.beta_available_3.all()
        row = receipts.loc[receipts.role.eq(population.role)].iloc[0]
        with (tmp_path / "families" / (row.family_id + ".pkl")).open("rb") as stream:
            item = pickle.load(stream)
        signals = scope["family_inference_signals"](item)
        assert len(signals.rows) == 92
        prior = market.index[market.index.get_loc(row.first_signal) - 1]
        assert signals.rows.session.min() == prior
        assert population.features.session.min() == row.first_signal
        assert not population.features.session.eq(prior).any()
        assert not {"mechanism", "true_beta", "family_id"}.intersection(
            signals.rows.columns
        )
