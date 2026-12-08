"""Independent arithmetic, information timing and clock oracles for evidence."""

from dataclasses import replace

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.features import FEATURE_COLUMNS, validate_feature_columns
from hedging.features.methods.market_residual_features import (
    EVIDENCE_COLUMNS,
    EvidenceSettings,
    build_evidence_features,
)
from hedging.reference import ReferenceResult, ReferenceSpecification

SETTINGS = EvidenceSettings(
    bounded_window=21,
    contribution_cap=2,
    market_lookback=63,
    market_min_periods=20,
    recent_energy_window=21,
    previous_energy_window=63,
)
INCLUDE = PairSelection(
    stock_terminal=True, stock_unknown=True, market_terminal=True, market_unknown=True
)


def reference(x, residual, scale=None, *, second_series=False):
    x, residual = np.asarray(x, float), np.asarray(residual, float)
    scale = np.ones(len(x)) if scale is None else np.asarray(scale, float)
    sessions = np.arange(len(x))
    ids = [7, 19] if second_series else [7]
    keys = pd.MultiIndex.from_product(
        [ids, sessions], names=["series_id", "session"]
    ).to_frame(index=False)
    stock = keys.assign(
        status="observed",
        excess_return=np.tile(residual, len(ids)),
        available_at=keys.session,
        is_terminal=False,
    ).dropna(subset=["excess_return"])
    market = pd.DataFrame(
        dict(
            session=sessions, status="observed", excess_return=x, available_at=sessions
        )
    ).dropna(subset=["excess_return"])
    history = prepare_observations(
        TradingCalendar(sessions), ids, stock, market, market_id="hand-market"
    )
    rows = keys.assign(
        market_excess=np.tile(x, len(ids)),
        residual=np.tile(residual, len(ids)),
        scale_before=np.tile(scale, len(ids)),
    )
    return ReferenceResult(
        rows,
        history,
        sessions[0],
        sessions[-1],
        ReferenceSpecification("hand-reference/v1", {}),
        INCLUDE,
        INCLUDE,
    )


def test_arithmetic_readiness_and_product_clipping():
    x = np.tile([-1.0, 1.0], 50)
    ref = reference(x, x * np.sqrt(20 / 19) * 10)
    result = build_evidence_features(ref, replace(SETTINGS, market_lookback=20))
    assert result.bounded_market_residual_score.first_valid_index() == 40
    assert result.local_residual_reversal.first_valid_index() == 1
    assert result.residual_energy_switch.first_valid_index() == 83
    np.testing.assert_allclose(
        result.bounded_market_residual_score.iloc[40:], 42 / np.sqrt(21 * 19 / 20)
    )
    np.testing.assert_allclose(result.residual_energy_switch.iloc[83:], 0, atol=1e-15)
    for pair, expected in (([2, -3], 6), ([2, 3], -6)):
        got = build_evidence_features(reference([-1, 1], pair), SETTINGS)
        assert got.local_residual_reversal.iloc[1] == expected
    own_scales = build_evidence_features(reference([-1, 1], [2, -3], [1, 3]), SETTINGS)
    assert own_scales.local_residual_reversal.iloc[1] == 2


@pytest.mark.parametrize(
    "old,recent,expected", [(1, 2, 0.6), (1, 0, -1), (0, 1, 1), (0, 0, 0)]
)
def test_disjoint_energy_windows(old, recent, expected):
    e = np.r_[np.full(63, old), np.full(21, recent)]
    got = build_evidence_features(reference(np.arange(84), e), SETTINGS)
    assert got.residual_energy_switch.iloc[-1] == pytest.approx(expected)


def test_missing_values_keep_the_clock_and_per_feature_readiness():
    x = np.tile([-1.0, 1.0], 100)
    e = np.ones(200)
    e[100] = np.nan
    result = build_evidence_features(reference(x, e), SETTINGS)
    assert result.local_residual_reversal.iloc[100:102].isna().all()
    assert result.local_residual_reversal.iloc[102] == -1
    assert result.bounded_market_residual_score.iloc[100:121].isna().all()
    assert np.isfinite(result.bounded_market_residual_score.iloc[121])
    assert result.residual_energy_switch.iloc[100:184].isna().all()
    assert result.residual_energy_switch.iloc[184] == 0
    scale = np.ones(200)
    scale[100:103] = [0, -1, np.nan]
    scaled = build_evidence_features(reference(x, np.ones(200), scale), SETTINGS)
    assert scaled.local_residual_reversal.iloc[100:104].isna().all()
    assert scaled.residual_energy_switch.iloc[100:104].eq(0).all()
    constant = build_evidence_features(reference(np.ones(100), np.ones(100)), SETTINGS)
    assert constant.bounded_market_residual_score.isna().all()


def test_future_changes_series_boundaries_order_and_metadata():
    x = np.tile([-1.0, 1.0], 70)
    ref = reference(x, np.linspace(-2, 3, 140), second_series=True)
    original = build_evidence_features(ref, SETTINGS)
    shuffled = replace(ref, rows=ref.rows.sample(frac=1, random_state=7))
    assert_frame_equal(original, build_evidence_features(shuffled, SETTINGS))
    altered = ref.rows.copy()
    altered.loc[
        altered.session > 100, ["market_excess", "residual", "scale_before"]
    ] *= 5
    altered["true_beta"] = 10000
    changed = build_evidence_features(replace(ref, rows=altered), SETTINGS)
    assert_frame_equal(
        original.loc[original.session <= 100], changed.loc[changed.session <= 100]
    )
    assert changed.loc[changed.session.eq(0), "local_residual_reversal"].isna().all()
    assert list(original) == ["series_id", "session", *EVIDENCE_COLUMNS]
    mirrored = ref.rows.copy()
    mirrored["residual"] *= -1
    opposite = build_evidence_features(replace(ref, rows=mirrored), SETTINGS)
    np.testing.assert_allclose(
        opposite.bounded_market_residual_score,
        -original.bounded_market_residual_score,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        opposite[list(EVIDENCE_COLUMNS[1:])],
        original[list(EVIDENCE_COLUMNS[1:])],
        equal_nan=True,
    )


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "extra", "series"])
def test_incomplete_or_mutated_grid_is_rejected(mutation):
    ref = reference(np.arange(100), np.ones(100))
    if mutation == "missing":
        ref = replace(ref, rows=ref.rows.drop(index=50))
    elif mutation == "duplicate":
        ref.rows.loc[99, "session"] = 98
    elif mutation == "extra":
        ref.rows.loc[99, "session"] = 101
    else:
        ref.rows.loc[99, "series_id"] = 19
    with pytest.raises(ValueError):
        build_evidence_features(ref, SETTINGS)


def test_overflow_rejected_before_clipping_and_dynamic_composition():
    x = np.r_[np.tile([-1.0, 1.0], 50), 1e308]
    with pytest.raises(FloatingPointError):
        build_evidence_features(reference(x, np.ones(len(x))), SETTINGS)
    ref = reference(np.tile([-1.0, 1.0], 60), np.ones(120))
    evidence = build_evidence_features(ref, SETTINGS)
    base = evidence[["series_id", "session"]].copy()
    for i, name in enumerate(FEATURE_COLUMNS[:8]):
        base[name] = float(i)
    joined = base.merge(
        evidence, on=["series_id", "session"], how="left", validate="one_to_one"
    )
    for extras, width in (
        ((), 9),
        ((EVIDENCE_COLUMNS[2],), 10),
        (EVIDENCE_COLUMNS[1:], 11),
    ):
        names = validate_feature_columns(
            (*FEATURE_COLUMNS[:8], EVIDENCE_COLUMNS[0], *extras)
        )
        assert len(names) == width and len(joined[list(names)]) == len(base)
        assert_frame_equal(
            joined[list(FEATURE_COLUMNS[:8])], base[list(FEATURE_COLUMNS[:8])]
        )


@pytest.mark.parametrize(
    "change",
    [
        {"bounded_window": True},
        {"recent_energy_window": 0},
        {"market_min_periods": 1},
        {"contribution_cap": float("inf")},
    ],
)
def test_invalid_settings(change):
    with pytest.raises(ValueError):
        replace(SETTINGS, **change)


def test_ready_rolling_overflow_cannot_masquerade_as_missing_history():
    with pytest.raises(FloatingPointError):
        build_evidence_features(
            reference(np.tile([-1e308, 1e308], 60), np.ones(120)), SETTINGS
        )
    with pytest.raises(FloatingPointError):
        build_evidence_features(
            reference(
                np.tile([-1.0, 1.0, 8e153 * np.sqrt(2)], 40), np.full(120, 1e-154)
            ),
            replace(SETTINGS, market_lookback=2, market_min_periods=2),
        )
