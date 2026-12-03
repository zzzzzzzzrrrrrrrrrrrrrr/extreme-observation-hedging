"""Ordered observable schemas; FEATURE_COLUMNS names the optional default set."""

from collections.abc import Iterable, Mapping

__all__ = ["FEATURE_COLUMNS", "validate_feature_columns"]


FEATURE_COLUMNS = (
    "beta_before",
    "beta_se_before",
    "standardized_residual",
    "market_excess",
    "residual_lag1_corr",
    "market_residual_product",
    "market_volatility",
    "fast_minus_slow_beta",
    "is_extreme",
)


def validate_feature_columns(
    feature_columns: Iterable[str], *, reserved: Iterable[str] = ()
) -> tuple[str, ...]:
    """Validate declared observables without importing simulation or supervision."""
    if isinstance(feature_columns, (str, set, frozenset, Mapping)):
        raise ValueError("Declare an ordered observable feature schema")
    names = tuple(feature_columns)
    forbidden = {
        *reserved,
        "series_id",
        "session",
        "signal_session",
        "true_beta",
        "mechanism",
        "family_id",
        "seed",
        "base_beta",
        "base_residual_scale",
        "market_sd",
        "calibration_id",
        "calibration_source_id",
        "source_series_id",
        "source_session",
        "generation_id",
        "dgp_id",
        "dgp_version",
        "innovation_group_id",
        "experiment_id",
        "plan_id",
        "clock_id",
        "source_id",
        "artifact_id",
        "feature_spec_id",
        "first_session",
        "first_signal_session",
        "last_session",
        "class_available",
        "reference_available",
        "split",
        "shock_start",
        "additive_shock",
        "residual_multiplier",
        "beta_jump",
        "is_warmup",
    }
    if (
        not names
        or not all(isinstance(name, str) and name.strip() for name in names)
        or len(names) != len(set(names))
        or forbidden.intersection(names)
        or any(
            name.startswith(("future_beta_", "target_", "beta_available_"))
            for name in names
        )
    ):
        raise ValueError(
            "Declare distinct observable feature names, excluding truth and metadata"
        )
    return names
