"""Training-only stable peer selection and observable evidence pooling.

Residual correlation selects related stocks; it does not establish that their
beta changes are shared. No simulation labels enter these calculations.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

__all__ = ["PeerSettings", "fit_peer_groups", "pool_evidence"]

_MEMBERSHIP_COLUMNS = (
    "focus_id",
    "peer_id",
    "rank",
    "correlation",
    "pre_correlation",
    "post_correlation",
    "pair_observations",
    "pre_pair_observations",
    "post_pair_observations",
    "common_dates",
    "split_date",
    "fit_end",
)


@dataclass(frozen=True, kw_only=True)
class PeerSettings:
    """Peer count, shared-date support and overall signed correlation floor."""

    n_peers: int
    min_common: int
    min_correlation: float

    def __post_init__(self):
        for name, minimum in (("n_peers", 1), ("min_common", 2)):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (
            isinstance(self.min_correlation, (bool, np.bool_))
            or not isinstance(self.min_correlation, Real)
            or not 0 <= self.min_correlation <= 1
        ):
            raise ValueError("min_correlation must be finite and in [0, 1]")


def _training_frame(residuals, training_end, split_date):
    if not isinstance(residuals, pd.DataFrame) or residuals.empty:
        raise ValueError("Supply a nonempty dated residual DataFrame")
    dates = residuals.index
    cutoff, split = pd.Timestamp(training_end), pd.Timestamp(split_date)
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or dates.hasnans
        or dates.tz is not None
        or not dates.is_unique
        or not dates.is_monotonic_increasing
        or not dates.equals(dates.normalize())
        or any(
            pd.isna(d) or d.tz is not None or d != d.normalize()
            for d in (cutoff, split)
        )
    ):
        raise ValueError("Supply ordered, unique timezone-free session dates")
    if dates[-1] > cutoff:
        raise ValueError("Residual observations extend beyond training_end")
    if not dates[0] < split <= dates[-1]:
        raise ValueError("split_date must leave observations in both training periods")
    ids = residuals.columns
    if not ids.is_unique or any(
        isinstance(sid, (bool, np.bool_)) or not isinstance(sid, Integral)
        for sid in ids
    ):
        raise ValueError("Residual columns must be unique integer stock IDs")
    frame = residuals.reindex(columns=sorted(ids)).astype(float)
    if np.isinf(frame.to_numpy()).any():
        raise ValueError("Residuals may be finite or missing, never infinite")
    return frame, cutoff, split


def _pair_counts(frame):
    observed = frame.notna().to_numpy(dtype=np.int64)
    return pd.DataFrame(
        observed.T @ observed, index=frame.columns, columns=frame.columns
    )


def fit_peer_groups(
    residuals: pd.DataFrame, *, training_end, split_date, settings: PeerSettings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Freeze positively related peers from two explicit training subperiods.

    Columns are integer stock IDs; unavailable residuals remain NaN on the
    ordered date grid. No supplied date may exceed ``training_end``. The first
    subperiod ends strictly before ``split_date``; the second includes that date.
    A candidate needs overall Pearson correlation >= ``min_correlation`` and
    > 0, at least ``min_common`` observed pairs, positive correlation in each
    subperiod, and at least ``min_common // 2`` pairs in each subperiod.

    Rank eligible candidates by decreasing overall correlation, then stock ID.
    Greedily add a peer only if the entire group retains ``min_common`` common
    training dates. Publish no partial groups. The audit retains every focal
    stock, candidate counts, and any partially selected peers with their overall
    and subperiod correlations and pair counts. ``common_dates`` counts the final
    whole group, separately from each focal-peer pair's support.

    Consumers apply memberships only after ``fit_end`` and keep membership and
    weights fixed when a peer becomes unavailable. Positive residual association
    does not imply that a subsequent beta intervention affects all members.
    """
    if not isinstance(settings, PeerSettings):
        raise TypeError("Supply PeerSettings")
    frame, cutoff, split = _training_frame(residuals, training_end, split_date)
    pre, post = frame.loc[frame.index < split], frame.loc[frame.index >= split]
    minimum_half = settings.min_common // 2
    correlations = frame.corr(min_periods=settings.min_common)
    pre_corr = pre.corr(min_periods=max(2, minimum_half))
    post_corr = post.corr(min_periods=max(2, minimum_half))
    pre_count, post_count = _pair_counts(pre), _pair_counts(post)
    pair_count = pre_count + post_count
    counts = frame.count()
    varying = frame.nunique(dropna=True).gt(1)
    observed = frame.notna()
    memberships, audits = [], []
    for focus in frame.columns:
        common = observed[focus].to_numpy(copy=True)
        ranking = correlations[focus].drop(index=focus)
        overall = ranking.loc[
            np.isfinite(ranking) & ranking.gt(0) & ranking.ge(settings.min_correlation)
        ]
        stable = overall.loc[
            pre_corr.loc[overall.index, focus].gt(0)
            & post_corr.loc[overall.index, focus].gt(0)
            & pre_count.loc[overall.index, focus].ge(minimum_half)
            & post_count.loc[overall.index, focus].ge(minimum_half)
        ]
        selected = []
        skips = 0
        status = "insufficient_peer_support"
        if counts[focus] < settings.min_common:
            status = "insufficient_focus_support"
        elif not varying[focus]:
            status = "constant_focus"
        else:
            candidates = sorted(stable.index, key=lambda sid: (-stable[sid], sid))
            for peer in candidates:
                proposed = common & observed[peer].to_numpy()
                if proposed.sum() < settings.min_common:
                    skips += 1
                    continue
                selected.append(
                    dict(
                        peer_id=int(peer),
                        correlation=float(stable[peer]),
                        pre_correlation=float(pre_corr.loc[peer, focus]),
                        post_correlation=float(post_corr.loc[peer, focus]),
                        pair_observations=int(pair_count.loc[peer, focus]),
                        pre_pair_observations=int(pre_count.loc[peer, focus]),
                        post_pair_observations=int(post_count.loc[peer, focus]),
                    )
                )
                common = proposed
                if len(selected) == settings.n_peers:
                    status = "available"
                    break
        n_common = int(common.sum())
        audits.append(
            dict(
                focus_id=int(focus),
                status=status,
                n_peers=len(selected),
                requested_peers=int(settings.n_peers),
                common_dates=n_common,
                training_observations=int(counts[focus]),
                pre_observations=int(pre[focus].count()),
                post_observations=int(post[focus].count()),
                overall_candidates=len(overall),
                stable_candidates=len(stable),
                common_support_skips=skips,
                split_date=split,
                fit_end=cutoff,
                **{
                    f"selected_{key}": [row[key] for row in selected]
                    for key in (
                        "peer_id",
                        "correlation",
                        "pre_correlation",
                        "post_correlation",
                        "pair_observations",
                        "pre_pair_observations",
                        "post_pair_observations",
                    )
                },
            )
        )
        if status == "available":
            memberships.extend(
                dict(
                    focus_id=int(focus),
                    rank=rank,
                    common_dates=n_common,
                    split_date=split,
                    fit_end=cutoff,
                    **row,
                )
                for rank, row in enumerate(selected, start=1)
            )
    return (
        pd.DataFrame(memberships, columns=list(_MEMBERSHIP_COLUMNS)),
        pd.DataFrame(audits),
    )


def pool_evidence(values: np.ndarray, *, own_weight: float) -> dict[str, np.ndarray]:
    """Pool synchronized evidence with fixed focal-versus-peer weights.

    ``values[..., members, sessions]`` places the focal stock first. Peers have
    equal weights within their fixed share. No sqrt(n) normalization is applied.
    Any missing peer makes peer_mean and pooled unavailable; pooled also requires
    the focal observation, including at own_weight 0 or 1. Do not drop sessions,
    replace missing members or renormalize weights before calling this function.
    """
    if (
        isinstance(own_weight, (bool, np.bool_))
        or not isinstance(own_weight, Real)
        or not 0 <= own_weight <= 1
    ):
        raise ValueError("own_weight must be finite and between zero and one")
    data = np.asarray(values, dtype=float)
    if data.ndim < 2 or min(data.shape) == 0 or data.shape[-2] < 2:
        raise ValueError("Supply nonempty [..., members>=2, sessions] evidence")
    if np.isinf(data).any():
        raise ValueError("Evidence may be finite or missing, never infinite")
    own, peers = data[..., 0, :].copy(), data[..., 1:, :]
    with np.errstate(over="raise", invalid="raise"):
        peer_mean = peers.mean(axis=-2)
        pooled = float(own_weight) * own + (1 - float(own_weight)) * peer_mean
        difference = own - peer_mean
    return {
        "own": own,
        "peer_mean": peer_mean,
        "pooled": pooled,
        "self_minus_peer": difference,
        "available_peer_count": np.isfinite(peers).sum(axis=-2),
    }
