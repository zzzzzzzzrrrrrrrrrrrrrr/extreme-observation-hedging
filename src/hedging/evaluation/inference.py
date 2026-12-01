"""Paired, synchronized resampling of dates or independent simulation groups."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

__all__ = ["calendar_block_interval", "family_interval", "Interval"]


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    draws: int
    finite_draws: int


def _integer(value, minimum):
    return (
        isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum
    )


def _percentile_interval(data, samples, statistic, *, draws, confidence):
    estimate = float(statistic(data))
    if not np.isfinite(estimate):
        raise ValueError("The comparison statistic is unavailable on the full sample")
    values = np.fromiter(
        (float(statistic(sample)) for sample in samples), dtype=float, count=draws
    )
    finite = int(np.isfinite(values).sum())
    if finite == draws:
        tail = (1 - confidence) / 2
        lo, hi = np.quantile(values, [tail, 1 - tail])
    else:
        # An undefined draw is reported. Dropping it would condition the interval
        # on a favorable pattern of available dates or class support.
        lo = hi = np.nan
    return Interval(estimate, float(lo), float(hi), confidence, draws, finite)


def _random_settings(draws, confidence, seed):
    if not _integer(draws, 2) or not _integer(seed, 0) or not 0 < confidence < 1:
        raise ValueError(
            "Supply at least two replicates, a nonnegative seed and confidence in (0,1)"
        )
    return np.random.default_rng(seed)


def calendar_block_interval(
    daily, *, calendar, first, last, statistic, block_length, draws, confidence, seed
):
    """Moving-block percentile interval on a complete market-session grid.

    daily has one row per session with every stock/method contribution to the
    same paired statistic summarized on that date. Include dates without usable
    intervals explicitly. Contiguous nonwrapping blocks are sampled uniformly
    with replacement and the concatenated draw is truncated to the original
    length. The statistic receives repeated date rows in their sampled order.
    """
    rng = _random_settings(draws, confidence, seed)
    first, last = calendar.position(first), calendar.position(last)
    sessions = calendar.sessions[first : last + 1]
    if (
        len(sessions) < 2
        or not _integer(block_length, 1)
        or block_length > len(sessions)
    ):
        raise ValueError("Choose a valid block length on at least two market sessions")
    if (
        daily.session.isna().any()
        or not daily.session.is_unique
        or len(daily) != len(sessions)
        or not daily.session.isin(sessions).all()
    ):
        raise ValueError(
            "Supply one row per expected calendar date, including unscoreable dates"
        )
    if "clock_id" in daily and not daily.clock_id.eq(calendar.clock_id).all():
        raise ValueError("Block inference uses another market clock")
    data = (
        daily.set_index("session")
        .reindex(sessions)
        .rename_axis("session")
        .reset_index()
    )
    length = len(data)
    offsets = np.arange(block_length)
    nblocks = (length + block_length - 1) // block_length

    def selections():
        for _ in range(draws):
            starts = rng.integers(0, length - block_length + 1, size=nblocks)
            yield data.iloc[(starts[:, None] + offsets).ravel()[:length]]

    return _percentile_interval(
        data, selections(), statistic, draws=draws, confidence=confidence
    )


def family_interval(rows, *, independent_group, statistic, draws, confidence, seed):
    """Resample whole independent simulation groups with all methods and windows.

    The column must identify shared-innovation groups across related families.
    If the frozen plan declares one family per independent group, family_id is
    appropriate. For an equal-group or nested statistic, group by the supplied
    resample_group column. It identifies each sampled occurrence, including
    repeated copies of the same original family.
    """
    rng = _random_settings(draws, confidence, seed)
    if "resample_group" in rows:
        raise ValueError(
            "resample_group is reserved for the sampled cluster occurrence"
        )
    if rows[independent_group].isna().any():
        raise ValueError("Missing independent simulation group")
    grouped = rows.groupby(independent_group, sort=False, observed=True)
    groups = list(grouped.indices.values())
    data = rows.assign(resample_group=grouped.ngroup().to_numpy())
    if len(groups) < 2:
        raise ValueError("Need at least two independent simulation groups")

    def selections():
        for _ in range(draws):
            chosen = rng.integers(0, len(groups), size=len(groups))
            blocks = [groups[g] for g in chosen]
            occurrence = np.repeat(
                np.arange(len(chosen)), [len(block) for block in blocks]
            )
            yield rows.iloc[np.concatenate(blocks)].assign(resample_group=occurrence)

    return _percentile_interval(
        data, selections(), statistic, draws=draws, confidence=confidence
    )
