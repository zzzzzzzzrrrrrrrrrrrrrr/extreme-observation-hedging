"""The no-data example delivers reproducible paired paths with explicit provenance."""

from pathlib import Path
import runpy

import numpy as np
import pandas as pd


def test_demo_pairs_all_shocks_and_identifies_synthetic_observations(
    tmp_path, monkeypatch
):
    example = Path(__file__).resolve().parents[1] / "scripts" / "demo_fixed_market.py"
    monkeypatch.chdir(tmp_path)
    demo = runpy.run_path(str(example))["demo_paths"]
    paths = demo(41)
    pd.testing.assert_frame_equal(demo(41), paths)
    assert not demo(42).stock_excess.equals(paths.stock_excess)
    assert list(tmp_path.iterdir()) == []
    assert set(paths.source) == {"synthetic-demo-v1"}
    assert set(paths.mechanism) == {"N", "O", "V", "B"}
    assert paths.groupby("session").market_excess.nunique().eq(1).all()
    assert (
        paths.loc[paths.is_warmup].groupby("session").stock_excess.nunique().eq(1).all()
    )
    onset = paths.loc[~paths.is_warmup].session.min()
    rows = paths.loc[paths.session.eq(onset)].set_index("mechanism")
    assert not rows.loc["N", "shock_start"]
    assert rows.loc[["O", "V", "B"], "shock_start"].all()
    assert rows.loc["V", "residual_multiplier"] > 1
    assert rows.loc["O", "stock_excess"] != rows.loc["N", "stock_excess"]
    assert np.isclose(abs(rows.loc["B", "true_beta"] - rows.loc["N", "true_beta"]), 0.4)
