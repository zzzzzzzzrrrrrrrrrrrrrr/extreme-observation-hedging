"""V2 paired-support and directional loss oracles, using only synthetic fixtures."""

from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest

from test_step8_hedge_evaluation import public_test_tape


def _module(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "notebooks" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


v1 = _module("step8_hedge_evaluation")
v2 = _module("step8_v2_evaluation")


def test_event_support_uses_original_cooldown_and_never_modifies_holdings():
    n = 38
    panel = pd.DataFrame(
        dict(
            series_id=16,
            session=pd.bdate_range("2010-01-04", periods=n),
            stock_excess=0.2,
            market_excess=0.1,
            stock_can_trade=True,
            market_can_trade=True,
            paired_return_available=True,
            is_terminal=False,
            is_extreme=False,
            beta_before=1.0,
            market_energy_5=1.0,
            size_quintile=2,
            v1_event_eligible=True,
        ),
        index=np.arange(n),
    )
    panel.loc[[3, 8, 13, 22], "is_extreme"] = True
    panel.at[3, "v1_event_eligible"] = False
    for name in v2.METHODS:
        panel[name + "_h2"] = 1.0
        panel[name + "_h3"] = 1.0
    panel.loc[[3, 13, 22], "v2_b_overlay_h2"] = 2.0
    panel.at[21, "v2_normal_overlay_h3"] = np.nan
    counts = v1._block_counts(n, 20, 1999, 17).astype(float)
    panel = public_test_tape(panel, v2.METHODS)
    _, coverage, table = v2._event_tables(panel, 0.5, counts)
    selected = table.query(
        "method=='v2_b_overlay' and reference=='bswa' and stratum=='all' and horizon==1"
    ).iloc[0]
    # Day 8 was suppressed by day 3's cooldown even though day 3 failed support.
    # Day 22 lacked a common prior signal. Day 13's revision has zero error.
    assert selected.events == 1
    assert selected.paired_mean_delta_mse == pytest.approx(-0.01)
    assert (
        coverage.query("horizon==1 and status=='missing_forecast'").events.item() == 2
    )
    original = panel.copy()
    accounts = {}
    v1.evaluate_real(
        panel,
        v2.METHODS,
        primary="bswa",
        energy_cut=0.5,
        band_quantiles=(),
        partial_fraction=None,
        draws=3,
        accounts=accounts,
    )
    table = v2._sequential_contrasts(panel, 0.5, counts, accounts)
    back = table.query(
        "method=='v2_b_overlay' and reference=='bswa' and stratum=='all'"
    ).iloc[0]
    # All three instructions act on their returns, including events excluded from A.
    assert back.paired_mean_delta_mse == pytest.approx(-3 * 0.01 / (n - 1))
    assert back.lower95 <= back.paired_mean_delta_mse <= back.upper95
    pd.testing.assert_frame_equal(panel, original)


def test_beta_uses_equal_prior_with_state_weighted_inside_stock_resampling():
    rows = []
    for sid in [100, 200]:
        for j, kind in enumerate(v2.STATES):
            for k in range(j + 1):
                row = dict(
                    stock_id=sid,
                    family_id=str(sid),
                    mechanism=kind,
                    variant="ordinary",
                    supervised=True,
                    v1_beta_eligible=True,
                    is_extreme=(kind == "B"),
                    market_energy_5=0.8,
                    base_weight=float(k + 2),
                    true_beta_h2=1.0,
                    true_beta_h3=2.0,
                )
                for h in (2, 3):
                    for name in v2.METHODS:
                        row[f"{name}_h{h}"] = row[f"true_beta_h{h}"] + (
                            2.0 if kind == "B" and name == "v2_b_overlay" else 0.0
                        )
                rows.append(row)
    # High error out-of-support and stress rows cannot contaminate the ordinary signal comparison.
    rows.extend(
        [
            dict(rows[-1], v1_beta_eligible=False, v2_b_overlay_h2=80.0),
            dict(rows[-1], variant="Vx2", v2_b_overlay_h2=80.0),
            dict(rows[-1], supervised=False, v2_b_overlay_h2=80.0),
        ]
    )
    _, diff = v2._beta_tables(pd.DataFrame(rows), 0.5)
    case = diff.query(
        "method=='v2_b_overlay' and reference=='primary_direct_ridge' and horizon==2"
    ).set_index("subset")
    assert case.loc["all", "stock_days"] == 20
    assert case.loc["all", "paired_mean_delta_beta_mse"] == pytest.approx(1.0)
    assert case.loc["extreme", "paired_mean_delta_beta_mse"] == pytest.approx(4.0)
    np.testing.assert_allclose(
        case.loc["all", ["lower95", "upper95"]].to_numpy(float), [1, 1]
    )
