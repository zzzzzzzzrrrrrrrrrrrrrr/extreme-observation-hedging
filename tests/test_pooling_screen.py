"""Information timing of the dense evidence used by the small peer screen."""

import numpy as np

from hedging.features.methods.market_residual_features import (
    EvidenceSettings,
    build_evidence_features_dense,
)


def test_dense_evidence_has_the_existing_formula_and_preserves_missing_dates():
    x = np.tile([1.0, -1.0], 5)[None, None]
    reference = {"market_excess": x, "residual": 2 * x, "scale_before": np.ones_like(x)}
    settings = EvidenceSettings(
        bounded_window=2,
        contribution_cap=10,
        market_lookback=2,
        market_min_periods=2,
        recent_energy_window=1,
        previous_energy_window=1,
    )
    full = build_evidence_features_dense(reference, settings)
    np.testing.assert_allclose(full[0, 0, 3:, 0], 2 * np.sqrt(2))
    np.testing.assert_allclose(full[0, 0, 3:, 1], 4)
    np.testing.assert_allclose(full[0, 0, 3:, 2], 0)
    missing = {key: value.copy() for key, value in reference.items()}
    missing["residual"][0, 0, 6] = np.nan
    result = build_evidence_features_dense(missing, settings)
    np.testing.assert_equal(result[:, :, :6], full[:, :, :6])
    assert np.isnan(result[0, 0, 6:8, 0]).all()
    assert np.isfinite(result[0, 0, 8:, 0]).all()


def test_dense_evidence_ignores_changes_after_each_signal():
    x = np.tile([1.0, -1.0], 5)[None, None]
    reference = {
        "market_excess": x,
        "residual": x.copy(),
        "scale_before": np.ones_like(x),
    }
    settings = EvidenceSettings(
        bounded_window=2,
        contribution_cap=2,
        market_lookback=2,
        market_min_periods=2,
        recent_energy_window=1,
        previous_energy_window=1,
    )
    first = build_evidence_features_dense(reference, settings)
    reference["residual"][..., 7:] = 50
    second = build_evidence_features_dense(reference, settings)
    np.testing.assert_equal(first[..., :7, :], second[..., :7, :])
