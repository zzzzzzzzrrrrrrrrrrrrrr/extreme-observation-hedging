import numpy as np
import pandas as pd
import pytest

from hedging.evaluation.pooling_beta import summarize_beta_response


def examples():
    rows = []
    for block in ("a", "b", "c"):
        for focus in (1, 2):
            for scenario, injection in (
                ("baseline", 0.0),
                ("B_focal", 0.2),
                ("B_peers_only", 0.0),
            ):
                rows.append(
                    dict(
                        focus_id=focus,
                        block_id=block,
                        day=21,
                        scenario=scenario,
                        sign=0 if scenario == "baseline" else 1,
                        focal_injection=injection,
                        own_beta_change=3 + injection,
                        pooled_beta_change=-2
                        + (0.0 if scenario == "baseline" else 0.1),
                    )
                )
    return pd.DataFrame(rows)


def test_response_is_relative_to_own_counterpart_not_unknown_historical_beta():
    tables = summarize_beta_response(examples(), endpoint=21, draws=99, seed=1)
    summary = tables["summary"].set_index("scenario")
    np.testing.assert_allclose(summary.single_response_mse, 0, atol=1e-30)
    assert summary.loc["B_focal", "pooled_response_mse"] == pytest.approx(0.01)
    assert summary.loc["B_peers_only", "pooled_response_mse"] == pytest.approx(0.01)
    assert summary.loc["B_peers_only", "lower"] == pytest.approx(0.01)
    assert summary.loc["B_peers_only", "upper"] == pytest.approx(0.01)


def test_response_needs_both_estimates_and_matching_unmodified_path():
    rows = examples()
    rows.loc[
        (rows.focus_id == 1) & (rows.scenario == "baseline"), "pooled_beta_change"
    ] = np.nan
    paths = summarize_beta_response(rows, endpoint=21, draws=99, seed=1)["paths"]
    assert not paths.loc[paths.focus_id == 1, "available"].any()
    assert paths.loc[paths.focus_id == 1, "single_response"].isna().all()
    missing = examples().drop(index=0)
    with pytest.raises(ValueError, match="counterpart"):
        summarize_beta_response(missing, endpoint=21, draws=99, seed=1)


def test_omitted_endpoint_and_duplicate_delivery_are_not_silent_exclusions():
    rows = examples()
    rows.loc[0, "day"] = 20
    with pytest.raises(ValueError, match="endpoint"):
        summarize_beta_response(rows, endpoint=21, draws=99, seed=1)
    duplicate = pd.concat([examples(), examples().iloc[:1]])
    with pytest.raises(ValueError, match="unique"):
        summarize_beta_response(duplicate, endpoint=21, draws=99, seed=1)
