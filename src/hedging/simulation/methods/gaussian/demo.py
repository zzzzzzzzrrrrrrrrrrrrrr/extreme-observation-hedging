"""Artificial Gaussian quote tapes for the offline replay example."""

import numpy as np
import pandas as pd

from hedging.domain import prepare_observations

__all__ = ["prices_and_history"]


def prices_and_history(
    seed,
    *,
    calendar,
    stock_id,
    market_id,
    market_sd,
    stock_beta,
    residual_sd,
    outliers,
    initial_stock_price,
    initial_market_price,
):
    """Generate raw closing prices and the same close-available excess returns.

    Each tape uses its own seeded Gaussian market and idiosyncratic innovations.
    outliers maps zero-based session positions to added stock returns. RF is
    zero, with no distributions or terminal events. This engineering fixture
    is separate from the calibrated N/O/V/B family generator.
    """
    dates = calendar.sessions
    if calendar.previous_session is None:
        raise ValueError("The quote tape needs a declared preceding price close")
    rng = np.random.default_rng(seed)
    market_moves = rng.normal(0.0, market_sd, len(dates))
    stock_moves = stock_beta * market_moves + rng.normal(0.0, residual_sd, len(dates))
    positions, sizes = list(outliers), list(outliers.values())
    stock_moves[positions] += sizes
    prices = pd.DataFrame(
        {
            "stock": initial_stock_price * (1 + stock_moves).cumprod(),
            "hedge": initial_market_price * (1 + market_moves).cumprod(),
        },
        index=dates,
    )
    prior = pd.DataFrame(
        {"stock": [initial_stock_price], "hedge": [initial_market_price]},
        index=[calendar.previous_session],
    )
    changes = pd.concat([prior, prices]).pct_change().loc[dates]
    market = pd.DataFrame(
        dict(
            session=dates,
            available_at=dates,
            status="observed",
            is_terminal=False,
            excess_return=changes.hedge.to_numpy(),
        )
    )
    stock = market.assign(series_id=stock_id, excess_return=changes.stock.to_numpy())
    return prices, prepare_observations(
        calendar, [stock_id], stock, market, market_id=market_id
    )
