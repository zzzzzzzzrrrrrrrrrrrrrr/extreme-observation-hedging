"""Experimental joint FHS background composed with the frozen fixed-market law.

These functions perform no I/O or fitting. Libraries use only the caller's
bounded training residuals. A generated N background is drawn once; subsequent
O/V/B interventions must not feed back into its volatility state.
"""

from collections.abc import Mapping
from dataclasses import asdict
from hashlib import sha256
import json
from numbers import Integral

import numpy as np
import pandas as pd

from hedging.simulation.methods.fixed_market import market_state

__all__ = ["make_libraries", "background_inputs", "draw_joint_background"]


MIN_TRAINING = 200
LIBRARY_VERSION = "joint-residual-fhs/L1/v1"


def _dates(index, *, last_year):
    if (
        not isinstance(index, pd.DatetimeIndex)
        or index.empty
        or index.hasnans
        or index.tz is not None
        or not index.is_unique
        or not index.is_monotonic_increasing
        or not index.equals(index.normalize())
        or index[0].year < 2006
        or index[-1].year > last_year
    ):
        raise ValueError(f"Expected ordered development dates within 2006--{last_year}")


def _market(market, law, *, last_year):
    if not isinstance(market, pd.Series):
        raise TypeError("Supply market excess returns as a dated Series")
    _dates(market.index, last_year=last_year)
    x = market.to_numpy(dtype=float, na_value=np.nan)
    if (
        not np.isfinite(x).all()
        or not np.isfinite(law.market_sd)
        or law.market_sd <= 0
        or not np.isfinite(law.jumps.cutoff)
        or law.jumps.cutoff <= 0
    ):
        raise ValueError("Market returns and frozen market scale/cutoff must be valid")
    return x


def _library_id(library, law):
    digest = sha256(
        json.dumps(
            {
                "version": LIBRARY_VERSION,
                "focus_id": int(library["focus_id"]),
                "members": list(map(int, library["members"])),
                "frozen_fit_id": law.fit_id,
                "volatility": asdict(law.volatility),
                "market_sd": law.market_sd,
                "cutoff": law.jumps.cutoff,
            },
            sort_keys=True,
        ).encode()
    )
    digest.update(library["source_sessions"].asi8.astype("<i8").tobytes())
    for name in ("innovations", "training_scales", "centering"):
        digest.update(np.asarray(library[name], dtype="<f8").tobytes())
    return LIBRARY_VERSION + "/" + digest.hexdigest()


def make_libraries(
    residual_frame, market, law, anchor_ids, *, group_size=10, min_common=252
):
    """Filter raw pre-update residuals and form training-only correlation groups.

    ``residual_frame`` is a wide date-by-integer-stock-ID frame. Each eligible
    column has at least 200 finite observations and positive sample SD (ddof=1).
    Raw residuals are divided by that SD without subtracting a preliminary mean.
    Missing dates remain in the existing ScoreVol filter. Neighbors are ranked
    by signed pairwise Pearson correlation of raw training residuals, with
    ascending stock ID breaking ties. Greedy admission skips a neighbor if the
    enlarged group's common filtered support would fall below ``min_common``.
    Only the final group's actual common rows are centered, without rescaling.
    """
    if not isinstance(residual_frame, pd.DataFrame):
        raise TypeError("Supply a wide dated residual DataFrame")
    _dates(residual_frame.index, last_year=2009)
    x = _market(market, law, last_year=2009)
    if not residual_frame.index.equals(market.index):
        raise ValueError("Residuals and market must have exactly the same dates")
    ids = residual_frame.columns
    if (
        not ids.is_unique
        or len(ids) == 0
        or any(isinstance(sid, bool) or not isinstance(sid, Integral) for sid in ids)
    ):
        raise ValueError("Residual columns must be unique integer stock IDs")
    if any(
        isinstance(value, bool) or not isinstance(value, Integral) or value < 2
        for value in (group_size, min_common)
    ):
        raise ValueError("Group size and common-date minimum must be integers >=2")
    focuses = tuple(anchor_ids)
    if len(set(focuses)) != len(focuses) or any(
        isinstance(sid, bool) or not isinstance(sid, Integral) for sid in focuses
    ):
        raise ValueError("Anchor IDs must be unique integer stock IDs")
    residuals = residual_frame.reindex(columns=sorted(ids)).astype(float)
    values = residuals.to_numpy()
    if np.isinf(values).any():
        raise ValueError("Residuals must be finite or missing, never infinite")
    count = residuals.count()
    scales = residuals.std(ddof=1)
    eligible = count.ge(MIN_TRAINING) & scales.gt(0) & np.isfinite(scales)
    eligible_ids = residuals.columns[eligible]
    standardized = residuals.loc[:, eligible_ids].div(scales[eligible_ids])
    spill, _, _ = market_state(x, law.market_sd)
    filtered = pd.DataFrame(
        law.volatility.filtered(
            standardized.to_numpy(), spill, cutoff=law.jumps.cutoff
        ),
        index=residuals.index,
        columns=eligible_ids,
    )
    if np.isinf(filtered.to_numpy()).any():
        raise ArithmeticError("The frozen filter produced infinite innovations")
    correlations = residuals.loc[:, eligible_ids].corr()
    libraries, audit = {}, []
    for focus in focuses:
        record = {
            "focus_id": int(focus),
            "training_observations": int(count.get(focus, 0)),
            "eligible_training_stocks": len(eligible_ids),
            "requested_group_size": int(group_size),
            "min_common": int(min_common),
            "members": (int(focus),),
            "common_dates": 0,
            "skipped_support": 0,
            "status": "ineligible_focus",
            "library_id": None,
        }
        if focus not in eligible_ids:
            audit.append(record)
            continue
        members = [focus]
        common = filtered[focus].notna().to_numpy()
        ranking = correlations[focus].drop(index=focus).dropna()
        ranking = sorted(ranking.index, key=lambda sid: (-ranking[sid], sid))
        for candidate in ranking:
            if len(members) == group_size:
                break
            proposed = common & filtered[candidate].notna().to_numpy()
            if proposed.sum() < min_common:
                record["skipped_support"] += 1
                continue
            members.append(candidate)
            common = proposed
        record.update(members=tuple(map(int, members)), common_dates=int(common.sum()))
        if len(members) < group_size or common.sum() < min_common:
            record["status"] = "insufficient_common_group"
            audit.append(record)
            continue
        innovations = filtered.loc[common, members].to_numpy(copy=True)
        centering = innovations.mean(axis=0)
        innovations -= centering
        library = {
            "focus_id": int(focus),
            "members": tuple(map(int, members)),
            "source_sessions": filtered.index[common].copy(),
            "innovations": innovations,
            "training_scales": scales.loc[members].to_numpy(copy=True),
            "centering": centering,
        }
        library["library_id"] = _library_id(library, law)
        libraries[int(focus)] = library
        record.update(status="available", library_id=library["library_id"])
        audit.append(record)
    return libraries, pd.DataFrame(audit)


def background_inputs(library, market, law, seed, preceding_market, anchor_scales):
    """Validate frozen library identity and return observable draw inputs.

    The six outputs are market returns, library innovations, anchor scales,
    lagged market spill, standardized market returns and lagged market variance.
    Independent controls may consume the market and scales without adopting FHS.
    """
    x = _market(market, law, last_year=2014)
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Supply a nonnegative integer seed")
    _dates(library["source_sessions"], last_year=2009)
    members = tuple(library["members"])
    innovations = np.asarray(library["innovations"], dtype=float)
    if (
        not members
        or len(set(members)) != len(members)
        or members[0] != library["focus_id"]
        or innovations.ndim != 2
        or innovations.shape != (len(library["source_sessions"]), len(members))
        or len(innovations) < 2
        or not np.isfinite(innovations).all()
    ):
        raise ValueError("Expected a finite, aligned library with its focus first")
    if library["library_id"] != _library_id(library, law):
        raise ValueError(
            "Library content or frozen filtering law differs from its identity"
        )
    if anchor_scales is None:
        anchor_scales = library["training_scales"]
    elif isinstance(anchor_scales, Mapping):
        if set(anchor_scales) != set(members):
            raise ValueError("Anchor scale mapping must identify every group member")
        anchor_scales = [anchor_scales[sid] for sid in members]
    scales = np.asarray(anchor_scales, dtype=float)
    if scales.shape != (len(members),) or not (
        np.isfinite(scales).all() and (scales > 0).all()
    ):
        raise ValueError("Supply a positive finite residual scale for each member")
    preceding = np.asarray(preceding_market, dtype=float)
    if preceding.ndim != 1 or not np.isfinite(preceding).all():
        raise ValueError("Preceding market returns must be a finite vector")
    spill, market_z, variance = market_state(x, law.market_sd, preceding)
    return x, innovations, scales.copy(), spill, market_z, variance


def _result(library, market, scales, epsilon, q, pre_log, flags, indices, **metadata):
    if not all(np.isfinite(a).all() for a in (epsilon, q, pre_log)):
        raise ArithmeticError(
            "The frozen background dynamics produced nonfinite values"
        )
    return {
        "library_id": library["library_id"],
        "focus_id": library["focus_id"],
        "members": tuple(library["members"]),
        "market_sessions": market.index.copy(),
        "anchor_scales": scales,
        "epsilon": epsilon,
        "innovations": q,
        "pre_log_scales": pre_log,
        "tail_flags": flags,
        "source_indices": indices,
        **metadata,
    }


def draw_joint_background(
    library, market, law, *, seed, preceding_market=(), anchor_scales=None
):
    """Draw iid whole rows (L=1) and restore each stock's causal residual scale.

    ``pre_log_scales`` stores f, so total sigma is anchor_scale * exp(f). The
    centered sampled q determines the tail mask abs(q)>cutoff. Tail observations
    remain in epsilon but contribute zero volatility score. Today's lagged
    market spill and score advance only the following day's state.
    """
    x, source, scales, spill, _, _ = background_inputs(
        library, market, law, seed, preceding_market, anchor_scales
    )
    indices = np.random.default_rng(seed).integers(len(source), size=len(x))
    q = source[indices].copy()
    flags = np.abs(q) > law.jumps.cutoff
    pre_log, epsilon = np.empty_like(q), np.empty_like(q)
    state = np.full(q.shape[1], law.volatility.location, dtype=float)
    for t in range(len(x)):
        pre_log[t] = state
        epsilon[t] = scales * np.exp(state) * q[t]
        score = np.where(flags[t], 0.0, law.volatility.score(q[t]))
        state = law.volatility.advance(state, score, spill[t])
    return _result(
        library,
        market,
        scales,
        epsilon,
        q,
        pre_log,
        flags,
        indices,
        method="joint-fhs-L1",
        tail_flag_rule="abs(centered_sampled_innovation)>frozen_cutoff",
        focal_reused=False,
    )
