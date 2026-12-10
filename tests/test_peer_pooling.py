"""Peer stability, common support and observable pooling contracts."""

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from hedging.features.methods.peer_pooling import (
    PeerSettings,
    fit_peer_groups,
    pool_evidence,
)

SETTINGS = PeerSettings(n_peers=2, min_common=6, min_correlation=0.2)
BOUNDS = dict(training_end="2009-12-31", split_date="2008-01-01")


def residual_panel():
    return pd.DataFrame(
        {
            40: [0, 1, 2, 4, 3, 5] * 2,
            30: [np.nan, np.nan, 2, 3, 4, 5] * 2,
            20: [0, 1, 2, 3, np.nan, np.nan] * 2,
            10: [0, 1, 2, 3, 4, 5] * 2,
            50: [1] * 12,
            60: [0, -1, -2, -3, -4, -5] * 2,
            70: [0, 1, np.nan, np.nan, np.nan, np.nan] * 2,
        },
        index=pd.bdate_range("2007-12-24", periods=12),
    )


def test_positive_ranking_ties_and_joint_support():
    frame = residual_panel()
    original = frame.copy(deep=True)
    members, audit = fit_peer_groups(frame, **BOUNDS, settings=SETTINGS)
    focus = members.loc[members.focus_id.eq(10)]
    # 20 and 30 tie at correlation one, but only four dates overlap jointly.
    assert focus.peer_id.tolist() == [20, 40]
    assert focus["rank"].tolist() == [1, 2]
    assert focus.common_dates.eq(8).all()
    assert focus.pair_observations.tolist() == [8, 12]
    assert focus.pre_pair_observations.tolist() == [4, 6]
    assert focus.post_pair_observations.tolist() == [4, 6]
    assert not members.focus_id.eq(members.peer_id).any()
    assert members.correlation.ge(0.2).all()
    assert members[["pre_correlation", "post_correlation"]].gt(0).all().all()
    statuses = audit.set_index("focus_id").status
    assert statuses.loc[50] == "constant_focus"
    assert statuses.loc[70] == "insufficient_focus_support"
    assert statuses.loc[60] == "insufficient_peer_support"
    assert not members.focus_id.isin([50, 60, 70]).any()
    assert set(audit.focus_id) == set(frame.columns)
    assert audit.set_index("focus_id").loc[10, "selected_peer_id"] == [20, 40]
    assert_frame_equal(frame, original)
    shuffled, other_audit = fit_peer_groups(
        frame[frame.columns[::-1]], **BOUNDS, settings=SETTINGS
    )
    assert_frame_equal(members, shuffled)
    assert_frame_equal(audit, other_audit)


def test_overall_correlation_does_not_replace_subperiod_stability_or_support():
    x = np.r_[np.arange(6), 10 + np.arange(6)]
    frame = pd.DataFrame(
        {
            1: x,
            2: np.r_[np.arange(6), 15 - np.arange(6)],
            3: x + np.tile([0, 0.1], 6),
            4: np.r_[0, 1, [np.nan] * 4, 10 + np.arange(6)],
        },
        index=residual_panel().index,
    )
    settings = PeerSettings(n_peers=1, min_common=6, min_correlation=0.2)
    members, audit = fit_peer_groups(frame, **BOUNDS, settings=settings)
    assert members.loc[members.focus_id.eq(1)].peer_id.tolist() == [3]
    row = audit.set_index("focus_id").loc[1]
    assert row.overall_candidates == 3
    assert row.stable_candidates == 1  # 2 reverses sign; 4 has only two early pairs
    strict = PeerSettings(n_peers=1, min_common=6, min_correlation=1.0)
    strict_members, _ = fit_peer_groups(residual_panel(), **BOUNDS, settings=strict)
    assert strict_members.loc[strict_members.focus_id.eq(10)].peer_id.tolist() == [20]


def test_disjoint_observations_are_not_compressed_or_partially_published():
    frame = pd.DataFrame(
        {
            1: [0, np.nan, 1, np.nan, 2, np.nan] * 2,
            2: [np.nan, 0, np.nan, 1, np.nan, 2] * 2,
        },
        index=residual_panel().index,
    )
    one = PeerSettings(n_peers=1, min_common=6, min_correlation=0.2)
    members, audit = fit_peer_groups(frame, **BOUNDS, settings=one)
    assert members.empty
    assert audit.status.eq("insufficient_peer_support").all()
    frame[3] = [0, 0, 1, 1, 2, 2] * 2
    members, audit = fit_peer_groups(frame, **BOUNDS, settings=SETTINGS)
    assert members.empty
    assert audit.n_peers.eq(1).all()
    assert audit.selected_correlation.map(len).eq(1).all()


def test_training_scope_and_identity_rejected():
    frame = residual_panel()
    with pytest.raises(ValueError, match="training_end"):
        fit_peer_groups(
            frame,
            training_end=frame.index[-2],
            split_date=BOUNDS["split_date"],
            settings=SETTINGS,
        )
    for split in [frame.index[0], pd.Timestamp("2008-02-01")]:
        with pytest.raises(ValueError, match="split_date"):
            fit_peer_groups(
                frame,
                training_end=BOUNDS["training_end"],
                split_date=split,
                settings=SETTINGS,
            )
    for invalid in (
        frame.iloc[::-1],
        frame.rename(columns={20: 10}),
        frame.rename(columns={20: "20"}),
        frame.rename(columns={20: True}),
        frame.rename(index={frame.index[-1]: frame.index[0]}),
        frame.astype(float).mask(frame.eq(5), np.inf),
    ):
        with pytest.raises(ValueError):
            fit_peer_groups(invalid, **BOUNDS, settings=SETTINGS)


def test_pool_excludes_self_and_preserves_missing_members():
    values = np.array([[10, 10, np.nan], [2, np.nan, 2], [4, 4, 4]], dtype=float)
    result = pool_evidence(values, own_weight=0.5)
    np.testing.assert_allclose(result["peer_mean"], [3, np.nan, 3], equal_nan=True)
    np.testing.assert_allclose(result["pooled"], [6.5, np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(
        result["self_minus_peer"], [7, np.nan, np.nan], equal_nan=True
    )
    np.testing.assert_array_equal(result["available_peer_count"], [2, 1, 2])
    for weight in [0.0, 1.0]:
        assert np.isnan(pool_evidence(values, own_weight=weight)["pooled"][1:]).all()


def test_pool_batch_shape_future_changes_and_truncation():
    values = np.arange(60, dtype=float).reshape(2, 3, 10)
    result = pool_evidence(values, own_weight=0.5)
    short = pool_evidence(values[..., :4], own_weight=0.5)
    changed = values.copy()
    changed[..., 4:] *= -10
    altered = pool_evidence(changed, own_weight=0.5)
    for name in result:
        assert result[name].shape == (2, 10)
        np.testing.assert_array_equal(short[name], result[name][..., :4])
        np.testing.assert_array_equal(altered[name][..., :4], short[name])


def test_invalid_pool_and_settings_inputs():
    base = dict(n_peers=4, min_common=252, min_correlation=0.2)
    for kwargs in (
        {"n_peers": 0},
        {"n_peers": True},
        {"min_common": 1},
        {"min_correlation": np.nan},
        {"min_correlation": True},
        {"min_correlation": -0.1},
        {"min_correlation": 1.1},
    ):
        with pytest.raises(ValueError):
            PeerSettings(**(base | kwargs))
    for weight in [np.nan, np.inf, True, -0.1, 1.1]:
        with pytest.raises(ValueError, match="own_weight"):
            pool_evidence(np.ones((5, 2)), own_weight=weight)
    for values in [np.ones(5), np.ones((1, 5)), np.ones((5, 0)), [[1, 2], [3, np.inf]]]:
        with pytest.raises(ValueError):
            pool_evidence(values, own_weight=0.5)
