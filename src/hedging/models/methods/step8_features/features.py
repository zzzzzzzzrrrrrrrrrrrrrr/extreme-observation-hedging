"""Extended observable decision-close features for the frozen Step 8 study."""

import numpy as np

from hedging.features import FEATURE_COLUMNS
from .benchmarks import bswa_beta, robust_wls_beta, rolling_ols_beta

FEATURE_SPEC_ID = "fixed-market-step8-causal-v1"
BASE_FEATURES = FEATURE_COLUMNS
BO_FEATURES = (
    "abs_delta_beta_5",
    "abs_delta_beta_20",
    "ols_minus_bswa",
    "abs_product_sum_5",
    "abs_product_sum_20",
    "product_sign_agreement_5",
    "product_sign_agreement_20",
    "local_slope_abs_t_5",
    "local_slope_abs_t_20",
    "next_day_reversal_ratio",
)
BV_FEATURES = (
    "market_energy_5",
    "market_energy_20",
    "market_residual_corr_5",
    "market_residual_corr_20",
    "bipower_sd_ratio_5_60",
    "market_downside_stress",
)


def step8_features(rows, *, base=None, include_robust=True):
    """Extend one stock's consecutive, ordered market-session reference rows.

    `base` is the original nine-feature delivery on exactly the same keys.
    It may alternatively be joined to `rows` by the caller. Windows use
    market-session positions, never a stock-only calendar compressed over gaps.
    Today's reference diagnostic is already anchored at t-1. For a window of k
    days we measure the local OLS slope against the reference preceding its
    first observation; the absolute local t diagnostic divides this deviation
    by its ordinary within-window OLS standard error conditional on that anchor.
    It is an identifying feature and carries no calibrated inference claim.
    """
    keys = ["series_id", "session"]
    if (
        rows.empty
        or rows["series_id"].nunique() != 1
        or not rows["session"].is_monotonic_increasing
        or rows["session"].duplicated().any()
    ):
        raise ValueError("Supply one stock in strictly increasing session order")
    if base is None:
        original = rows.loc[:, [*keys, *BASE_FEATURES]]
    else:
        if (
            not rows[keys]
            .reset_index(drop=True)
            .equals(base[keys].reset_index(drop=True))
        ):
            raise ValueError(
                "Original features and reference rows must have matching keys"
            )
        original = base.loc[:, [*keys, *BASE_FEATURES]].set_axis(rows.index)
    out = original.copy()
    selected = rows["update_applied"]
    x = rows["market_excess"].where(selected)
    y = rows["stock_excess"].where(selected)
    market = rows["market_excess"]
    residual = rows["residual"]
    u = out["standardized_residual"]
    product = u * market
    out["beta_after"] = rows["beta_after"]
    out["rolling_ols_beta"] = rolling_ols_beta(x, y)
    out["bswa_beta"] = bswa_beta(x, y)
    out["ols_minus_bswa"] = out["rolling_ols_beta"] - out["bswa_beta"]
    if include_robust:
        out["robust_wls_beta"] = robust_wls_beta(x, y)

    for k in (5, 20):
        # k complete paired returns and a strictly earlier reference for each local fit.
        xv = x.rolling(k).var()
        cov = x.rolling(k).cov(y)
        slope = cov.div(xv.where(xv > 0))
        delta = slope - rows["beta_before"].shift(k - 1)
        out[f"abs_delta_beta_{k}"] = delta.abs()
        yvar = y.rolling(k).var()
        explained = slope * cov
        residual_var = yvar - explained
        tolerance = 32 * np.finfo(float).eps * (yvar.abs() + explained.abs())
        slope_se2 = residual_var.where(residual_var > tolerance).div((k - 2) * xv)
        out[f"local_slope_abs_t_{k}"] = delta.abs().div(
            slope_se2.where(slope_se2 > 0).pow(0.5)
        )
        out[f"abs_product_sum_{k}"] = product.rolling(k).sum().abs()
        # 1 for unanimous same-sign products, 0 for a balanced or all-zero window.
        out[f"product_sign_agreement_{k}"] = np.sign(product).rolling(k).mean().abs()
        out[f"market_energy_{k}"] = market.pow(2).rolling(k).sum()
        corr = market.rolling(k).corr(residual)
        out[f"market_residual_corr_{k}"] = corr.where(np.isfinite(corr)).clip(-1, 1)

    out["next_day_reversal_ratio"] = -u.div(u.shift().where(u.shift() != 0))
    # K daily returns contain K-1 adjacent pairs. The common pi/2 factor cancels.
    products = residual.abs() * residual.abs().shift()
    long_bp = products.rolling(59).mean()
    out["bipower_sd_ratio_5_60"] = (
        products.rolling(4).mean().div(long_bp.where(long_bp > 0)).pow(0.5)
    )
    lagged_sd = market.shift().rolling(20).std()
    out["market_downside_stress"] = (
        market.lt(-2 * lagged_sd).astype(float).where(market.notna() & lagged_sd.gt(0))
    )
    return out
