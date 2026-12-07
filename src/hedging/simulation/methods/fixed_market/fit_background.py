"""Calibrate the stock background on training residuals conditional on realized SPY."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .background import JumpLaw, ScoreVol, market_state


__all__ = ["BackgroundFit", "fit_background"]


@dataclass(frozen=True)
class BackgroundFit:
    """The fitted N law and the evidence from both passes of its volatility filter."""

    first_pass: ScoreVol
    score_vol: ScoreVol
    jump_law: JumpLaw
    market_sd: float
    stock_cut: float
    training_names: int
    training_rows: int
    convergence: dict

    def as_record(self):
        """Produce the background-fit fields consumed by the frozen-law loader."""
        return {
            "A": asdict(self.first_pass),
            "B": asdict(self.score_vol),
            "jumps": asdict(self.jump_law),
            "radius": self.jump_law.branching_radius,
            "market_sd": self.market_sd,
            "stock_cut": self.stock_cut,
            "training_names": self.training_names,
            "training_rows": self.training_rows,
            "convergence": self.convergence,
        }


def fit_background(sessions, market_excess, residuals) -> BackgroundFit:
    """Fit the two-pass Beta-t-EGARCH filter, jump clock and signed tails.

    The caller supplies one excess SPY return per training session and a
    session-by-cohort matrix of raw, pre-update stock residuals. Keep NaNs
    on missing stock days so the filters advance on the common market clock.
    """
    dates = pd.DatetimeIndex(sessions)
    if (
        dates.empty
        or dates.hasnans
        or not dates.is_unique
        or not dates.is_monotonic_increasing
        or dates[0].year < 2006
        or dates[-1].year > 2009
    ):
        raise ValueError("Expected unique, ordered training sessions in 2006–2009")
    x = np.asarray(market_excess, dtype=float)
    e = np.asarray(residuals, dtype=float)
    if x.shape != (len(dates),) or e.ndim != 2 or len(e) != len(dates):
        raise ValueError(
            "Market and residual arrays must align with the training clock"
        )
    if not np.isfinite(x).all() or np.isinf(e).any():
        raise ValueError(
            "Expected finite market returns and finite or missing residuals"
        )

    eligible = np.isfinite(e).sum(axis=0) >= 200
    if not eligible.any():
        raise ValueError("No stock has at least 200 finite training residuals")
    market_sd = float(np.std(x, ddof=1))
    stock_e = e[:, eligible]
    stock_sd = np.nanstd(stock_e, axis=0, ddof=1)
    if not (market_sd > 0 and (stock_sd > 0).all()):
        raise ValueError("Market and eligible stock scales must be positive")
    y = stock_e / stock_sd
    spill, market_z, _ = market_state(x, market_sd)
    first, first_log = ScoreVol.fit(y, spill)
    z_first = first.filtered(y, spill)
    cutoff = float(np.nanquantile(np.abs(z_first), 0.95))
    second, second_log = ScoreVol.fit(y, spill, jump_mask=np.abs(z_first) > cutoff)
    z_second = second.filtered(y, spill, cutoff=cutoff)
    jumps, jump_log = JumpLaw.fit(z_second, market_z, spill, cutoff)
    if not jumps.branching_radius < 1:
        raise ArithmeticError("Fitted jump clock is not subcritical")
    return BackgroundFit(
        first_pass=first,
        score_vol=second,
        jump_law=jumps,
        market_sd=market_sd,
        stock_cut=cutoff,
        training_names=int(eligible.sum()),
        training_rows=int(np.isfinite(y).sum()),
        convergence={"A": first_log, "B": second_log, **jump_log},
    )
