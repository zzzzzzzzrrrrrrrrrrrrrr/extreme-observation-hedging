"""Frozen directional agreement and null-adjusted BSWA hedge corrections."""

import numpy as np
import pandas as pd

OBSERVABLE_COLUMNS = (
    "series_id",
    "session",
    "bswa_h2",
    "bswa_h3",
    "v2_b_overlay_h2",
    "v2_b_overlay_h3",
)
_NULL_MASS = {"N": 4 / 9, "O": 2.5 / 9, "V": 2.5 / 9}


def _ordered_proposals(frame, rho):
    if not np.isfinite(rho) or not 0 < rho <= 1:
        raise ValueError("Carry-forward decay must be in (0,1]")
    extras = set(frame) - set(OBSERVABLE_COLUMNS) - {"variant"}
    if extras:
        raise ValueError(
            f"Supply only observable inputs to the directional rule: {sorted(extras)}"
        )
    keys = ["series_id", *(["variant"] if "variant" in frame else [])]
    clock = frame[[*keys, "session"]].reset_index(drop=True)
    if clock.isna().any().any() or clock.duplicated().any():
        raise ValueError(
            "Each series/variant/session must identify one ordered path row"
        )
    order = clock.sort_values([*keys, "session"], kind="stable").index.to_numpy()
    starts = ~clock.iloc[order].duplicated(keys).to_numpy()
    ordered = {}
    for h in (2, 3):
        baseline = frame[f"bswa_h{h}"].to_numpy(dtype=float)[order]
        c1 = frame[f"v2_b_overlay_h{h}"].to_numpy(dtype=float)[order]
        correction = np.full(len(frame), np.nan)
        valid = np.isfinite(c1) & np.isfinite(baseline)
        correction[valid] = c1[valid] - baseline[valid]
        previous = np.roll(correction, 1)
        previous[starts] = np.nan
        raw = 2 * correction - np.where(np.isfinite(previous), previous, 0.0)
        lag_raw = np.roll(raw, 1)
        lag_raw[starts] = np.nan
        ready = np.isfinite(raw) & np.isfinite(lag_raw)
        agree = ready & (np.sign(raw) == np.sign(lag_raw))
        confirmed = np.where(np.isfinite(raw), 0.0, np.nan)
        confirmed[agree] = np.sign(raw[agree]) * np.minimum(
            abs(raw[agree]), rho * abs(lag_raw[agree])
        )
        ordered[h] = (baseline, raw, confirmed, ready)
    return order, starts, ordered


def _restore(columns, index, order):
    inverse = np.empty(len(order), dtype=np.intp)
    inverse[order] = np.arange(len(order))
    return pd.DataFrame(
        {name: values[inverse] for name, values in columns.items()}, index=index
    )


def proposal_table(frame, rho):
    """Invert the C1 half update, then find the agreeing proposal at each close."""
    order, _, ordered = _ordered_proposals(frame, rho)
    data = {}
    for h, (_, raw, confirmed, ready) in ordered.items():
        data.update(
            {f"raw_h{h}": raw, f"confirmed_h{h}": confirmed, f"pair_ready_h{h}": ready}
        )
    return _restore(data, frame.index, order)


def calibrate_null(proposals_frame):
    """Left weighted 90th percentiles on ordinary, paired-ready calibration N/O/V.

    Within each null mechanism base weights sum to its specified mixture mass.
    Strictly larger magnitudes activate after shrinkage; mass tied at q is rejected.
    """
    frame = proposals_frame
    if (
        "role" in frame
        and not frame.role.isin(["calibration", "probability_calibration"]).all()
    ):
        raise ValueError("Calibrate the null radius only on the calibration role")
    eligible = (
        frame.variant.eq("ordinary")
        & frame.supervised.eq(True)
        & frame.mechanism.isin(_NULL_MASS)
    )
    radii, evidence = {}, []
    for h in (2, 3):
        selected = frame.loc[eligible & frame[f"pair_ready_h{h}"].eq(True)]
        magnitudes = np.abs(selected[f"confirmed_h{h}"].to_numpy(dtype=float))
        base = selected.base_weight.to_numpy(dtype=float)
        if (
            not np.isfinite(base).all()
            or (base < 0).any()
            or not np.isfinite(magnitudes).all()
        ):
            raise ValueError(
                "Ready null proposals require finite magnitudes and nonnegative finite weights"
            )
        # Preserve ties and the empirical left-quantile convention at 90%.
        states = selected.mechanism.to_numpy()
        effective = np.zeros(len(selected), dtype=np.longdouble)
        support = {}
        for state, mass in _NULL_MASS.items():
            members = (states == state) & (base > 0)
            if not members.any():
                raise ValueError(
                    f"No positively weighted calibration support for {state}, horizon {h}"
                )
            w = base[members].astype(np.longdouble)
            w = w / w.max()
            effective[members] = (w / w.sum()) * mass
            support[state] = members
        positive = effective > 0
        values = magnitudes[positive]
        # Compress ties before constructing the empirical CDF so a point mass at
        # zero is one jump independent of the order of its member observations.
        ranks = np.argsort(values, kind="stable")
        sorted_values, sorted_w = values[ranks], effective[positive][ranks]
        first = np.r_[0, np.flatnonzero(np.diff(sorted_values)) + 1]
        cum = np.add.accumulate(np.add.reduceat(sorted_w, first))
        j = np.searchsorted(cum, np.longdouble("0.9") * cum[-1], side="left")
        q = float(sorted_values[first[j]])
        radii[h] = q
        for state, mask in {**support, "pooled": positive}.items():
            w, v = effective[mask], magnitudes[mask]
            active = v > q
            evidence.append(
                dict(
                    horizon=h,
                    mechanism=state,
                    radius=q,
                    n=int(mask.sum()),
                    positive_weight_rows=int(mask.sum()),
                    base_weight_sum=float(base[mask].sum()),
                    effective_mass=float(w.sum()),
                    accepted_n=int(active.sum()),
                    accepted_weighted_mass=float(w[active].sum()),
                    accepted_rate=float(w[active].sum() / w.sum()),
                    strictly_below_rate=float(w[v < q].sum() / w.sum()),
                    at_radius_rate=float(w[v == q].sum() / w.sum()),
                )
            )
    return radii, pd.DataFrame(evidence)


def _half_update(accepted, starts):
    """Filter each contiguous finite segment once, with an initial correction of zero."""
    from scipy.signal import lfilter

    valid = np.isfinite(accepted)
    prev_valid = np.roll(valid, 1)
    next_valid = np.roll(valid, -1)
    start = np.flatnonzero(valid & (starts | ~prev_valid))
    end = np.flatnonzero(valid & (np.roll(starts, -1) | ~next_valid)) + 1
    correction = np.full_like(accepted, np.nan)
    for a, b in zip(start, end, strict=True):
        correction[a:b] = lfilter([0.5], [1.0, -0.5], accepted[a:b])
    return correction


def predict_directional(frame, rho, radii):
    """Publish BSWA plus a half-smoothed accepted correction without using truth fields."""
    if set(radii) != {2, 3} or any(not np.isfinite(q) or q < 0 for q in radii.values()):
        raise ValueError(
            "Supply a frozen finite nonnegative radius for horizons 2 and 3"
        )
    order, starts, ordered = _ordered_proposals(frame, rho)
    levels = {}
    for h, (baseline, _, m0, _) in ordered.items():
        shrunk = np.sign(m0) * np.maximum(abs(m0) - radii[h], 0.0)
        levels[f"v3_confirm_h{h}"] = baseline + _half_update(m0, starts)
        levels[f"v3_null_h{h}"] = baseline + _half_update(shrunk, starts)
    return _restore(levels, frame.index, order)
