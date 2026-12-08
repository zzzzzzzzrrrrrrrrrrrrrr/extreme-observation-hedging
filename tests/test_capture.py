"""Over/under-capture of the true beta change after a simulated event."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hedging.domain import PairSelection
from hedging.evaluation import score_capture, summarize_capture
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods import beta_experiments as bx


def frames(paths):
    """paths: {sid: (mechanism, true_beta, estimate, jump, shock, x)} on 4 sessions."""
    truth, estimates = [], []
    for sid, (mech, beta, est, jump, shock, x) in paths.items():
        n = len(beta)
        truth.append(
            pd.DataFrame(
                dict(
                    series_id=sid,
                    session=range(1, n + 1),
                    mechanism=mech,
                    true_beta=beta,
                    beta_jump=jump,
                    additive_shock=shock,
                    market_excess=x,
                )
            )
        )
        estimates.append(
            pd.DataFrame(dict(series_id=sid, session=range(1, n + 1), beta_after=est))
        )
    events = pd.DataFrame(dict(series_id=list(paths), event_session=2))
    return pd.concat(estimates), pd.concat(truth), events


def test_hand_computed_capture():
    zero, x = [0.0] * 4, [0.01, 0.02, 0.01, 0.01]
    estimates, truth, events = frames(
        {
            # Jump +0.5; estimate moves +0.2 then +0.6.
            "up": (
                "B",
                [1, 1.5, 1.5, 1.5],
                [1, 1.2, 1.6, 1.6],
                [0, 0.5, 0, 0],
                zero,
                x,
            ),
            # Jump -0.4; estimate moves -0.1.
            "down": (
                "B",
                [1, 0.6, 0.6, 0.6],
                [1, 0.9, 0.9, 0.9],
                [0, -0.4, 0, 0],
                zero,
                x,
            ),
            # +3% shock with x = +2%: pull +1.5; estimate wrongly moves +0.1.
            "shock": ("O", [1] * 4, [1, 1.1, 1.05, 1.0], zero, [0, 0.03, 0, 0], x),
        }
    )
    s = score_capture(estimates, truth, events, horizons=(0, 1, 5)).set_index(
        ["series_id", "horizon"]
    )
    assert s.loc[("up", 0)].under_capture == pytest.approx(0.3)
    assert s.loc[("up", 0)].capture_ratio == pytest.approx(0.4)
    assert s.loc[("up", 1)].over_capture == pytest.approx(0.1)
    assert s.loc[("down", 0)].under_capture == pytest.approx(0.3)
    assert s.loc[("down", 0)].over_capture == 0
    assert s.loc[("shock", 0)].event_pull == pytest.approx(1.5)
    assert s.loc[("shock", 0)].over_capture == pytest.approx(0.1)
    assert np.isnan(s.loc[("shock", 0)].capture_ratio)
    assert s.loc[("shock", 5)].status == "beyond_path"
    summary = summarize_capture(s.reset_index())
    assert set(summary.mechanism) == {"B", "O"}
    assert (
        summary.loc[summary.mechanism.eq("B") & summary.horizon.eq(0)].paths.item() == 2
    )


def test_unavailable_and_undirected_events():
    zero, x = [0.0] * 4, [0.01] * 4
    estimates, truth, events = frames(
        {
            "quiet": ("N", [1] * 4, [1] * 4, zero, zero, x),
            "missing": (
                "B",
                [1, 1.5, 1.5, 1.5],
                [np.nan, 1.2, 1.3, 1.3],
                [0, 0.5, 0, 0],
                zero,
                x,
            ),
        }
    )
    s = score_capture(estimates, truth, events, horizons=(0,)).set_index("series_id")
    assert s.loc["quiet"].status == "no_direction"
    assert s.loc["missing"].status == "estimate_unavailable"
    with pytest.raises(ValueError, match="horizons"):
        score_capture(estimates, truth, events, horizons=(-1,))
    with pytest.raises(ValueError, match="capture columns"):
        score_capture(
            estimates, truth.drop(columns="market_excess"), events, horizons=(0,)
        )
    with pytest.raises(ValueError, match="missing from truth"):
        score_capture(estimates, truth, events.assign(event_session=9), horizons=(0,))
    with pytest.raises(ValueError, match="preceding"):
        score_capture(estimates, truth, events.assign(event_session=1), horizons=(0,))


def test_team_ew_under_captures_jumps_and_over_captures_shocks():
    settings = replace(bx.PILOT, observation_design="isolated")
    families = run_monte_carlo(
        bx.BetaExperimentFamily(settings),
        [FamilyRequest(f"c{i}", i, {"O": 1, "B": 2}) for i in range(20)],
    )
    select = PairSelection(
        stock_terminal=False,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=False,
    )
    scores = []
    for family in families:
        sessions = family.history.calendar.sessions
        rows = estimate_reference(
            family.history,
            ReferenceSettings(half_life=63, min_observations=60, shrinkage=0.0),
            residual_selection=select,
            update_selection=select,
            start=sessions[0],
            end=sessions[-1],
        ).rows
        market = rows[["series_id", "session", "market_excess"]]
        truth = family.truth.merge(market, on=["series_id", "session"])
        events = truth.loc[truth.is_event, ["series_id", "session"]].rename(
            columns={"session": "event_session"}
        )
        scores.append(score_capture(rows, truth, events, horizons=(0, 60)))
    summary = summarize_capture(pd.concat(scores)).set_index(["mechanism", "horizon"])
    # A permanent +0.5 jump is under-captured; a temporary shock is over-captured.
    assert summary.loc[("B", 0)].under_capture == pytest.approx(0.39, abs=0.05)
    assert summary.loc[("B", 60)].under_capture < summary.loc[("B", 0)].under_capture
    assert summary.loc[("B", 0)].over_capture == 0
    assert summary.loc[("O", 0)].over_capture == pytest.approx(0.11, abs=0.03)
    assert summary.loc[("O", 0)].under_capture == 0
