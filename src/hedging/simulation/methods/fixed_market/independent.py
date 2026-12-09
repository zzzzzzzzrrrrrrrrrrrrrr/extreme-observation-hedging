"""Independent fixed-law backgrounds for explicitly supplied stock scales."""

from numbers import Integral

import numpy as np

from .background import FixedDesignBackground, market_state

__all__ = ["draw_independent_background"]


def draw_independent_background(
    market, law, scales, *, seed, preceding_market=(), focal_background=None
):
    """Draw independent fixed backgrounds, optionally reuse the first stock's N.

    market is a finite vector on a complete ordered session grid, and scales
    contains one positive residual scale per stock. No empirical library or
    group identity enters this calculation. Each stock uses its own SeedSequence
    child stream. focal_background, when supplied, contains original decimal
    epsilon and latent boolean tail_flags drawn at the same first-stock scale.
    Those flags cannot be recovered by thresholding epsilon: JumpLaw centers
    marks. Innovation and pre-log-scale audit arrays use the existing ScoreVol
    update. Added O/V/B interventions never enter the background dynamics.
    """
    x = np.asarray(market, dtype=float)
    scales = np.asarray(scales, dtype=float)
    preceding = np.asarray(preceding_market, dtype=float)
    if (
        x.ndim != 1
        or len(x) == 0
        or not np.isfinite(x).all()
        or not np.isfinite(law.market_sd)
        or law.market_sd <= 0
        or not np.isfinite(law.jumps.cutoff)
        or law.jumps.cutoff <= 0
    ):
        raise ValueError("Market returns and frozen market scale/cutoff must be valid")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Supply a nonnegative integer seed")
    if (
        scales.ndim != 1
        or len(scales) == 0
        or not (np.isfinite(scales).all() and (scales > 0).all())
    ):
        raise ValueError("Supply a positive finite residual scale for each stock")
    if preceding.ndim != 1 or not np.isfinite(preceding).all():
        raise ValueError("Preceding market returns must be a finite vector")
    spill, market_z, variance = market_state(x, law.market_sd, preceding)
    design = FixedDesignBackground(
        x, spill, market_z, variance, law.volatility, law.jumps
    )
    shape = (len(x), len(scales))
    epsilon, q, pre_log = (np.empty(shape) for _ in range(3))
    flags = np.empty(shape, dtype=bool)
    streams = np.random.SeedSequence(seed).spawn(len(scales))
    for j, stream in enumerate(streams):
        if j == 0 and focal_background is not None:
            focal = np.asarray(focal_background["epsilon"], dtype=float)
            focal_flags = np.asarray(focal_background["tail_flags"])
            if (
                focal.shape != (len(x),)
                or focal_flags.shape != (len(x),)
                or focal_flags.dtype != np.dtype(bool)
                or not np.isfinite(focal).all()
            ):
                raise ValueError(
                    "Focal reuse needs aligned epsilon and original boolean flags"
                )
            epsilon[:, j], flags[:, j] = focal, focal_flags
        else:
            path, flags[:, j] = design.draw_with_flags(np.random.default_rng(stream))
            epsilon[:, j] = scales[j] * path.stock_innovations
        state = law.volatility.location
        for t in range(len(x)):
            pre_log[t, j] = state
            q[t, j] = epsilon[t, j] / (scales[j] * np.exp(state))
            score = 0.0 if flags[t, j] else law.volatility.score(q[t, j])
            state = law.volatility.advance(state, score, spill[t])
    if not all(np.isfinite(a).all() for a in (epsilon, q, pre_log)):
        raise ArithmeticError(
            "The frozen background dynamics produced nonfinite values"
        )
    return {
        "anchor_scales": scales.copy(),
        "epsilon": epsilon,
        "innovations": q,
        "pre_log_scales": pre_log,
        "tail_flags": flags,
        "source_indices": None,
        "method": "fixed-independent",
        "tail_flag_rule": "original_FixedDesignBackground_latent_jump_flags",
        "focal_reused": focal_background is not None,
    }
