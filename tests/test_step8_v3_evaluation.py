"""Frozen pair directions and date-resampled risk metrics on constructed outcomes."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from test_step8_hedge_evaluation import public_test_tape


def _notebook(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "notebooks" / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


v1 = _notebook("step8_hedge_evaluation")
v2 = _notebook("step8_v2_evaluation")
v3 = _notebook("step8_v3_evaluation")


def test_pooled_expected_shortfall_matches_explicit_replicated_dates_including_ties():
    rng = np.random.default_rng(940)
    loss = rng.integers(-5, 15, (29, 11)).astype(float)
    loss[1] = np.nan
    loss[5:9, :2] = np.nan
    loss[17, :4] = [158, 88, 88, 71]
    weights = v1._block_counts(29, 3, 90, 55)
    weights[0] = 0
    weights[0, 1] = 29
    estimates = v3._pooled_es_draws(loss, weights)
    for estimate, sample in zip(estimates, weights, strict=True):
        raw = np.repeat(loss, sample, axis=0)
        observed = raw[np.isfinite(raw)]
        if len(observed):
            tail = observed[observed >= np.quantile(observed, 0.99)]
            assert estimate == pytest.approx(tail.mean())
        else:
            assert np.isnan(estimate)


def test_public_wrapper_keeps_all_seven_direct_pairs_and_paired_n(tmp_path):
    n = 43
    real = pd.DataFrame(
        dict(
            session=pd.bdate_range("2009-02-02", periods=n),
            series_id=81,
            stock_excess=0.02,
            market_excess=0.01,
            stock_can_trade=True,
            market_can_trade=True,
            paired_return_available=True,
            is_terminal=False,
            beta_before=1.0,
            market_energy_5=1.0,
            size_quintile=3,
            is_extreme=False,
            v1_event_eligible=True,
        )
    )
    real.loc[[3, 8, 14, 26], "is_extreme"] = True
    real.loc[3, "v1_event_eligible"] = False
    # The early extreme still occupies its seven-day cooldown. On remaining
    # event dates the previous H3 is 1, and each revision issues its H2 level.
    holdings = dict(
        v3_confirm=2.0,
        v3_null=1.25,
        v2_b_overlay=1.5,
        bswa=1.0,
        primary_direct_ridge=0.5,
    )
    for method, level in holdings.items():
        real[method + "_h2"] = level
        real[method + "_h3"] = 1.0
    lag = np.arange(-1, 23)
    parts = []
    for stock in (11, 99):
        for state, variant in [(s, "ordinary") for s in "NOVB"] + [
            ("V", "Vx1.5"),
            ("V", "Vx2"),
        ]:
            truth = np.where((lag >= 0) & (state == "B"), 2.0, 1.0)
            part = pd.DataFrame(
                dict(
                    relative_day=lag,
                    stock_id=stock,
                    family_id=str(stock),
                    mechanism=state,
                    variant=variant,
                    market_excess=0.01,
                    stock_excess=0.01 * truth,
                    true_beta=truth,
                    beta_before=1.0,
                    supervised=(lag >= 0) & (lag <= 19),
                    v1_beta_eligible=True,
                    base_weight=1.0,
                    true_beta_h2=np.where(state == "B", 2.0, 1.0),
                    true_beta_h3=np.where(state == "B", 2.0, 1.0),
                    is_extreme=lag == 0,
                    market_energy_5=1.0,
                )
            )
            for method, level in holdings.items():
                for h in (2, 3):
                    part[method + f"_h{h}"] = level
            parts.append(part)
    results = v3.evaluate_v3(
        public_test_tape(real, v3.METHODS),
        public_test_tape(pd.concat(parts, ignore_index=True), v3.METHODS),
        tmp_path,
        0.5,
    )
    expected_pairs = set(v3.PAIRS)
    for key in (
        "sim_dynamic_contrasts",
        "sim_beta_contrasts",
        "real_event_contrasts",
        "real_contrasts",
        "real_economic_contrasts",
    ):
        diff = results[key]
        assert set(zip(diff.method, diff.reference, strict=True)) == expected_pairs
        assert (tmp_path / (key + ".csv")).exists()

    def get(key, **sel):
        frame = results[key]
        for field, value in sel.items():
            frame = frame[frame[field] == value]
        assert len(frame) == 1
        return frame.iloc[0]

    pair = dict(method="v3_confirm", reference="bswa")
    b = get(
        "sim_dynamic_contrasts", **pair, variant="ordinary", mechanism="B", energy="all"
    )
    assert b.paired_mean_delta_mse == pytest.approx(-1e-4)
    # N incurs +1e-4 of MSE, B avoids 1e-4 of MSE. The gain double difference is +2e-4.
    assert b.paired_delta_incremental_gain_vs_N == pytest.approx(2e-4)
    e = get("real_event_contrasts", **pair, horizon=1, stratum="all")
    assert e.events == 2 and e.paired_mean_delta_mse == pytest.approx(-1e-4)
    control = dict(method="v2_b_overlay", reference="bswa")
    base = get("sim_beta_contrasts", **control, horizon=2, subset="all")
    # C1 has 0.25 error in all states, BSWA has unit error in B and zero in N/O/V.
    assert base.paired_mean_delta_beta_mse == pytest.approx(0.0)
    assert get(
        "sim_beta_contrasts", **pair, horizon=3, subset="all"
    ).paired_mean_delta_beta_mse == pytest.approx(0.5)
    both = get("real_economic_contrasts", **pair, metric="mean_net_excess_10bp")
    absolute = results["real_sequential"].query("stratum == 'all'").set_index("method")
    assert both.paired_difference == pytest.approx(
        absolute.loc["v3_confirm", "mean_net_excess_10bp"]
        - absolute.loc["bswa", "mean_net_excess_10bp"]
    )
