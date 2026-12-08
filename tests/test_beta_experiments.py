"""Three-experiment beta simulator: team contract, pairing and the methodology pilot."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods import beta_experiments as bx

IDS = {"N": 1, "O": 2, "V": 3, "B": 4}


def generate(settings=None, seed=5, family_id="f", ids=IDS, **window):
    generator = bx.BetaExperimentFamily(settings or bx.ExperimentSettings(), **window)
    return generator(family_id=family_id, path_ids=ids, seed=seed)


def paths(family):
    """Truth arrays keyed by mechanism."""
    mechanism = family.path_manifest.set_index("series_id").mechanism
    return {
        mechanism[sid]: frame.reset_index(drop=True)
        for sid, frame in family.truth.groupby("series_id")
    }


def observed(family):
    """Observable stock and market returns per mechanism (no truth used)."""
    view = family.history.at_session_closes().reset_index()
    mechanism = family.path_manifest.set_index("series_id").mechanism
    return {
        mechanism[sid]: (
            frame.stock_excess.to_numpy(float),
            frame.market_excess.to_numpy(float),
        )
        for sid, frame in view.groupby("series_id")
    }


def spy_window(settings, end="2012-12-31"):
    days = pd.bdate_range(end=end, periods=settings.n_sessions + 1)
    rng = np.random.default_rng(0)
    market = pd.Series(0.012 * rng.standard_normal(len(days)), index=days)
    return market.iloc[1:], days[0]


def test_monte_carlo_contract_and_replay():
    requests = [FamilyRequest(f"f{i}", i, IDS) for i in range(3)]
    generator = bx.BetaExperimentFamily(bx.ExperimentSettings())
    first = run_monte_carlo(generator, requests)
    again = run_monte_carlo(generator, requests)
    for a, b in zip(first, again):
        assert a.generation_id == b.generation_id
        assert a.dgp_id == bx.DGP_ID and a.dgp_version == bx.DGP_VERSION
        assert set(a.path_manifest.mechanism) == set(IDS)
        assert (a.path_manifest.first_signal_session == a.event_session).all()
        assert len(a.truth) == 4 * 313
    assert len({o.generation_id for o in first}) == 3


def test_paths_share_draws_and_differ_only_by_their_mechanism():
    s = bx.ExperimentSettings()
    family = generate(s)
    truth, obs = paths(family), observed(family)
    tau = s.event_index
    n_beta = truth["N"].true_beta.to_numpy()
    # O and V keep the baseline beta; B adds one permanent jump at tau.
    assert np.array_equal(truth["O"].true_beta, n_beta)
    assert np.array_equal(truth["V"].true_beta, n_beta)
    np.testing.assert_allclose(
        truth["B"].true_beta - n_beta, 0.5 * (np.arange(313) >= tau)
    )
    assert truth["B"].beta_jump.to_numpy().nonzero()[0].tolist() == [tau]
    # Random-walk beta with sqrt(q) = 0.02.
    assert np.std(np.diff(n_beta)) == pytest.approx(0.02, rel=0.15)
    # All four warm-ups are identical (clean); returns diverge only afterwards.
    for mechanism in "OVB":
        assert np.array_equal(obs[mechanism][0][:tau], obs["N"][0][:tau])
    # O differs from N exactly on contaminated sessions, by (k-1) * epsilon.
    o = truth["O"]
    assert not o.shock_start[:tau].any() and o.shock_start.any()
    diff = obs["O"][0] - obs["N"][0]
    np.testing.assert_allclose(diff, o.additive_shock, atol=1e-15)
    assert np.array_equal(diff != 0, o.shock_start.to_numpy())
    # V inflates the residual to the mixture's variance after the warm-up.
    v = truth["V"].residual_multiplier.to_numpy()
    assert (v[:tau] == 1).all()
    assert v[tau:] == pytest.approx(np.sqrt(0.95 + 0.05 * 25))


def test_same_seed_pairs_cells_across_family_ids():
    grid = bx.scenario_grid()
    a = generate(grid["jump-up-0.5"], family_id="a", ids={"N": 1, "B": 2})
    b = generate(grid["jump-down-0.1"], family_id="b", ids={"N": 1, "B": 2})
    assert a.innovation_group_id == b.innovation_group_id
    na, nb = observed(a)["N"][0], observed(b)["N"][0]
    assert np.array_equal(na, nb)
    assert set(a.path_manifest.series_id).isdisjoint(b.path_manifest.series_id)
    assert generate(seed=6).innovation_group_id != a.innovation_group_id


def test_isolated_and_matched_observation_designs():
    s = bx.ExperimentSettings(observation_design="isolated", isolated_shock=0.03)
    o = paths(generate(s))["O"]
    assert o.additive_shock.to_numpy().nonzero()[0].tolist() == [s.event_index]
    assert o.additive_shock[s.event_index] == 0.03

    m = replace(s, observation_design="matched", beta_jump=-0.25)
    obs = observed(generate(m))
    tau = m.event_index
    # Same event-day return, different true betas afterwards.
    assert obs["O"][0][tau] == pytest.approx(obs["B"][0][tau])
    assert obs["O"][0][tau + 1] != pytest.approx(obs["B"][0][tau + 1])


def test_historical_spy_window():
    s = bx.ExperimentSettings()
    window, previous = spy_window(s)
    family = generate(s, market=window, previous_session=previous)
    _, x = observed(family)["N"]
    np.testing.assert_allclose(x, window.to_numpy())
    assert family.event_session == window.index[s.event_index]

    long = pd.Series(np.zeros(800), index=pd.bdate_range("2008-01-01", periods=800))
    drawn, before = bx.draw_market_window(long, s, np.random.default_rng(1))
    assert len(drawn) == s.n_sessions and before < drawn.index[0]
    assert long.index.get_loc(before) + 1 == long.index.get_loc(drawn.index[0])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"end": "2016-06-30"}, "end by 2014"),
        ({"settings": bx.PILOT}, "Gaussian market"),
    ],
)
def test_market_window_rules(kwargs, message):
    s = kwargs.get("settings", bx.ExperimentSettings())
    window, previous = spy_window(
        bx.ExperimentSettings(), kwargs.get("end", "2012-12-31")
    )
    with pytest.raises(ValueError, match=message):
        bx.BetaExperimentFamily(s, market=window, previous_session=previous)
    with pytest.raises(ValueError, match="n_sessions"):
        bx.BetaExperimentFamily(
            bx.ExperimentSettings(), market=window.iloc[1:], previous_session=previous
        )
    with pytest.raises(ValueError, match="previous session"):
        bx.BetaExperimentFamily(bx.ExperimentSettings(), previous_session=previous)
    with pytest.raises(ValueError, match="longer"):
        bx.draw_market_window(window, bx.ExperimentSettings(), np.random.default_rng(0))


@pytest.mark.parametrize(
    "field, value",
    [
        ("warmup_sessions", 0),
        ("post_event_sessions", 1.5),
        ("observation_design", "other"),
        ("residual_sd", 0.0),
        ("state_sd", -0.1),
        ("contamination_probability", 1.5),
        ("contamination_scale", 0.5),
        ("beta_jump", float("nan")),
        ("alpha", True),
        ("event_market_return", float("inf")),
        ("zero_event_residual", 1),
        ("risk_free_return", -2.0),
    ],
)
def test_settings_validation(field, value):
    with pytest.raises(ValueError):
        bx.ExperimentSettings(**{field: value})


def test_rejects_duplicate_tokens_and_impossible_returns():
    with pytest.raises(ValueError, match="distinct"):
        generate(ids={"N": 1, "O": 1})
    with pytest.raises(ValueError, match="total return"):
        generate(bx.ExperimentSettings(market_sd=5.0))


def test_scenario_grid_cells():
    grid = bx.scenario_grid()
    assert len(grid) == 1 + 9 + 6
    assert grid["mixture-p0.1-k8"].contamination_scale == 8
    assert grid["jump-down-0.25"].beta_jump == -0.25
    with pytest.raises(TypeError):
        grid["new"] = bx.ExperimentSettings()  # type: ignore[index]


def _filter(y, x, robust, q=0.02**2, r=0.01**2, c=0.02):
    """Methodology appendix filter: Kalman (omega = 1) or WoLF-IMQ."""
    b, p_var = 1.0, 0.1**2
    out = np.empty_like(y)
    for t in range(len(y)):
        prior = p_var + q
        v = y[t] - b * x[t]
        w = 1 / (1 + (v / c) ** 2) if robust else 1.0
        k = w * prior * x[t] / (r + w * prior * x[t] ** 2)
        b, p_var = b + k * v, (1 - k * x[t]) * prior
        out[t] = b
    return out


def test_pilot_reproduces_the_methodology_direction():
    """Section 4: WoLF helps after a temporary shock and hurts after a jump."""
    tau = bx.PILOT.event_index
    families = run_monte_carlo(
        bx.BetaExperimentFamily(bx.PILOT),
        [FamilyRequest(f"p{i}", i, {"O": 1, "B": 2}) for i in range(150)],
    )
    loss = {(m, r): [] for m in "OB" for r in (False, True)}
    revision = {r: [] for r in (False, True)}
    for family in families:
        for mechanism, (y, x) in observed(family).items():
            assert y[tau] == pytest.approx(0.09)  # both paths return 9%
            for robust in (False, True):
                h = _filter(y, x, robust)
                e = y[tau + 1 :] - h[tau:-1] * x[tau + 1 :]
                loss[mechanism, robust].append(np.mean(e**2))
                if mechanism == "O":
                    revision[robust].append(h[tau] - h[tau - 1])
    gain = {m: 1 - np.mean(loss[m, True]) / np.mean(loss[m, False]) for m in "OB"}
    assert gain["O"] > 0 > gain["B"]
    assert gain["B"] == pytest.approx(-0.0608, abs=0.03)
    assert np.mean(revision[False]) == pytest.approx(0.1903, abs=0.02)
    assert np.mean(revision[True]) == pytest.approx(0.0846, abs=0.02)
