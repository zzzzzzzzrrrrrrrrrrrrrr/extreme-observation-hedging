"""Read saved membership and validate security identifiers without changing the draw."""

from decimal import Decimal, InvalidOperation
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype

__all__ = ["SPY_PERMNO", "load_fixed_cohort"]


SPY_PERMNO = 84398
_INT64_LIMIT = 2**63


def _integer_value(value):
    # Object/string input may exceed float64 precision. Parse each original value.
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        raise ValueError
    if isinstance(value, str):
        value = Decimal(value)
    if isinstance(value, Decimal):
        if not value.is_finite() or not 0 < value < _INT64_LIMIT:
            raise ValueError
    elif not isinstance(value, (Integral, float, np.floating)):
        raise ValueError
    integer = int(value)
    if not 0 < integer < _INT64_LIMIT or value != integer:
        raise ValueError
    return integer


def positive_permnos(values, name: str) -> pd.Series:
    """Return strictly positive int64 identifiers, keeping a Series' index and name."""
    if not isinstance(values, pd.Series):
        # Preserve mixed Python scalars before pandas can coerce them to floats.
        values = pd.Series(values, dtype=object)
    error = f"{name} requires positive integer PERMNOs representable as int64."
    if values.empty:
        return values.astype("int64")
    if is_integer_dtype(values.dtype) or is_float_dtype(values.dtype):
        if values.isna().any():
            raise ValueError(error)
        if is_float_dtype(values.dtype):
            if not np.isfinite(values).all() or not values.eq(np.trunc(values)).all():
                raise ValueError(error)
        if int(values.min()) < 1 or int(values.max()) >= _INT64_LIMIT:
            raise ValueError(error)
        return values.astype("int64")
    try:
        # Categorical.map also visits unused categories, which are not members.
        return values.astype(object).map(_integer_value).astype("int64")
    except (ValueError, TypeError, OverflowError, InvalidOperation):
        raise ValueError(error) from None


def load_fixed_cohort(path: str | Path) -> pd.DataFrame:
    """Load the study's saved 500-stock Parquet, retaining its order and metadata."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing cohort Parquet file: {path}")
    cohort = pd.read_parquet(path)
    if "permno" not in cohort.columns:
        raise ValueError("The fixed cohort is missing the permno column.")
    ids = positive_permnos(cohort["permno"], "The fixed cohort")
    if len(ids) != 500 or not ids.is_unique or ids.eq(SPY_PERMNO).any():
        raise ValueError(
            "The fixed cohort requires 500 distinct stock PERMNOs excluding SPY."
        )
    cohort["permno"] = ids
    return cohort
