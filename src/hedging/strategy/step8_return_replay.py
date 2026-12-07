"""Batched fixed-coefficient return replay for the Step 8 development policies."""

from dataclasses import dataclass

import numpy as np

__all__ = ["LIMITS", "replay_development_panel"]


LIMITS = (-1.0, 2.0)


@dataclass
class Account:
    gross: np.ndarray
    unhedged: np.ndarray
    turnover: np.ndarray
    distance: np.ndarray
    opening: np.ndarray
    stock_open: np.ndarray


def replay_development_panel(
    y,
    x,
    stock_trade,
    hedge_trade,
    terminal,
    forecast,
    *,
    band=0.0,
    fraction=1.0,
    initial=1.0,
):
    """Same close sequencing as replay_returns; evaluate entire issuer panel at once."""
    n, stocks = y.shape
    init = np.zeros(stocks, bool)
    exited = np.zeros(stocks, bool)
    stock = np.zeros(stocks, bool)
    hedge = np.zeros(stocks)
    gross = np.full_like(y, np.nan, dtype=float)
    unhedged = gross.copy()
    opening = np.zeros_like(gross)
    stock_open = np.zeros_like(y, bool)
    distance = gross.copy()
    turnover = np.zeros_like(gross)
    for i in range(n):
        stock_open[i], opening[i] = stock, hedge
        yy = np.where(stock, y[i], 0.0)
        xx = np.where(hedge != 0, x[i], 0.0)
        observed = (stock | (hedge != 0)) & np.isfinite(yy) & np.isfinite(xx)
        gross[i] = np.where(observed, yy - hedge * xx, np.nan)
        unhedged[i] = np.where(observed, yy, np.nan)
        exited |= terminal[i]
        can = stock_trade[i] & hedge_trade[i] & ~exited
        close = exited | (can & (i == n - 1))
        hedge = np.where(close & hedge_trade[i], 0.0, hedge)
        stock = np.where(close, False, stock)
        live = can & (i != n - 1)
        enter = live & ~init
        if i:
            target = np.clip(forecast[i - 1], *LIMITS)
            regular = live & init & np.isfinite(target)
            gap = np.abs(target - hedge)
            distance[i] = np.where(regular, gap, np.nan)
            trade = regular & (gap > band) & ~np.isclose(gap, band, rtol=1e-14, atol=0)
            hedge = np.where(trade, hedge + fraction * (target - hedge), hedge)
        hedge = np.where(enter, np.clip(initial, *LIMITS), hedge)
        stock |= enter
        init |= enter
        turnover[i] = np.abs(hedge - opening[i])
    return Account(gross, unhedged, turnover, distance, opening, stock_open)
