"""Empirical ordinary innovations with parametric tails and causal volatility.

Standalone generation and explicit treatment reuse are separate entry points.
No operation generates a fixed control as a prerequisite.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from numbers import Integral

import numpy as np
import pandas as pd

from hedging.domain import TradingCalendar, prepare_observations
from hedging.simulation import FamilyRequest, SimulationOutput
from hedging.simulation.methods.fixed_market import (
    paired_paths,
    market_state,
    stock_return,
)


__all__ = [
    "make_body_library",
    "draw_body_background",
    "apply_body_background",
    "EmpiricalBodyFamily",
]

DGP_ID = "fixed-market-empirical-body"
DGP_VERSION = "stock-day-body/frozen-jumps-and-interventions/v1"
COPIED_FIELDS = (
    "true_beta",
    "shock_start",
    "additive_shock",
    "residual_multiplier",
    "beta_jump",
    "is_warmup",
)


def _hash(*values):
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _dates(dates, last_year):
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or dates.empty
        or dates.hasnans
        or dates.tz is not None
        or not dates.is_unique
        or not dates.is_monotonic_increasing
        or not dates.equals(dates.normalize())
        or dates[0].year < 2006
        or dates[-1].year > last_year
    ):
        raise ValueError(f"Expected ordered daily dates within 2006--{last_year}")


def _filter_spec(law):
    return {
        "volatility": asdict(law.volatility),
        "market_sd": float(law.market_sd),
        "cutoff": float(law.jumps.cutoff),
    }


def _library_identity(library):
    metadata = {
        key: value
        for key, value in library.items()
        if key not in {"values", "library_id"}
    }
    digest = sha256(json.dumps(metadata, sort_keys=True).encode())
    digest.update(np.asarray(library["values"], dtype="<f8").tobytes())
    return "empirical-body/v1/" + digest.hexdigest()


def make_body_library(residual_frame, market, law):
    """Pool all eligible ordinary filtered stock-days with equal empirical mass.

    Eligibility requires >=200 finite raw pre-update residuals and positive
    sample SD (ddof=1). Missing calendar dates remain in the frozen ScoreVol
    filter. Its finite innovations satisfying abs(q)<=cutoff enter this library
    without further centering or variance normalization. The stored variance
    has ddof=0 because the empirical distribution assigns mass 1/n to each row.
    """
    if not isinstance(residual_frame, pd.DataFrame) or not isinstance(
        market, pd.Series
    ):
        raise TypeError("Supply a wide residual frame and an aligned market Series")
    _dates(residual_frame.index, 2009)
    if not residual_frame.index.equals(market.index):
        raise ValueError("Residual and market dates must match exactly")
    if not residual_frame.columns.is_unique or any(
        isinstance(sid, bool) or not isinstance(sid, Integral)
        for sid in residual_frame.columns
    ):
        raise ValueError("Use unique integer stock IDs for residual columns")
    residuals = residual_frame.reindex(columns=sorted(residual_frame.columns)).astype(
        float
    )
    x = market.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(x).all() or np.isinf(residuals.to_numpy()).any():
        raise ValueError("Market must be finite; residuals may be finite or missing")
    scales = residuals.std(ddof=1)
    eligible = residuals.count().ge(200) & scales.gt(0) & np.isfinite(scales)
    if not eligible.any():
        raise ValueError("No stock has 200 finite residuals and positive sample SD")
    names = residuals.columns[eligible]
    standardized = residuals[names].div(scales[names]).to_numpy()
    spill, _, _ = market_state(x, law.market_sd)
    q = law.volatility.filtered(standardized, spill, cutoff=law.jumps.cutoff)
    if np.isinf(q).any() or not (
        np.isfinite(law.jumps.cutoff) and law.jumps.cutoff > 0
    ):
        raise ValueError("The frozen cutoff and filtered innovations must be finite")
    finite = np.isfinite(q)
    ordinary = finite & (np.abs(q) <= law.jumps.cutoff)
    values = np.sort(q[ordinary])
    if values.size == 0 or not values.var() > 0:
        raise ValueError(
            "The ordinary empirical body must be nonempty and nondegenerate"
        )
    source = sha256(b"bounded-raw-training-residuals-and-market/v1")
    for frame in (residuals, market):
        source.update(
            pd.util.hash_pandas_object(frame, index=True)
            .to_numpy(dtype="<u8")
            .tobytes()
        )
    source.update(json.dumps(list(map(int, residuals.columns))).encode())
    library = {
        "values": values,
        "mean": float(values.mean()),
        "variance": float(values.var(ddof=0)),
        "cutoff": float(law.jumps.cutoff),
        "training_scales": {int(sid): float(scales[sid]) for sid in names},
        "coverage": {
            "first_session": str(residuals.index[0].date()),
            "last_session": str(residuals.index[-1].date()),
            "training_sessions": len(residuals),
            "input_stocks": len(residuals.columns),
            "eligible_stocks": len(names),
            "finite_filtered_rows": int(finite.sum()),
            "body_rows": int(ordinary.sum()),
            "tail_rows": int((finite & ~ordinary).sum()),
            "body_rows_by_stock": {
                int(sid): int(n)
                for sid, n in zip(names, ordinary.sum(axis=0), strict=True)
            },
        },
        "source_id": source.hexdigest(),
        "frozen_fit_id": law.fit_id,
        "filter_spec": _filter_spec(law),
        "weighting": "equal mass per retained stock-day",
        "post_filter_transform": "none",
    }
    library["library_id"] = _library_identity(library)
    return library


def _verify_library(library, law):
    values = np.asarray(library["values"], dtype=float)
    if (
        library["library_id"] != _library_identity(library)
        or library["frozen_fit_id"] != law.fit_id
        or library["filter_spec"] != _filter_spec(law)
    ):
        raise ValueError(
            "Empirical body content or frozen filter differs from its identity"
        )
    if (
        values.ndim != 1
        or len(values) < 2
        or not np.isfinite(values).all()
        or not (values[1:] >= values[:-1]).all()
        or not (np.abs(values) <= law.jumps.cutoff).all()
        or not values.var() > 0
        or library["mean"] != float(values.mean())
        or library["variance"] != float(values.var(ddof=0))
    ):
        raise ValueError("Empirical body values or declared moments are inconsistent")
    return values


def _volatility_path(q, flags, spill, volatility, scale):
    state = volatility.location
    pre_log, epsilon = np.empty(len(q)), np.empty(len(q))
    for t in range(len(q)):
        pre_log[t] = state
        epsilon[t] = scale * (np.exp(state) * q[t])
        score = 0.0 if flags[t] else volatility.score(q[t])
        state = volatility.advance(state, score, spill[t])
    return pre_log, epsilon


def draw_body_background(
    law, library, market, *, seed, residual_scale, preceding_market=()
):
    """Generate the candidate background without generating a fixed family.

    The caller supplies the innovation stream seed. The fixed method publishes
    branch details explicitly; no RNG interception or duplicated clock is used.
    """
    if not isinstance(market, pd.Series):
        raise TypeError("Supply a dated market Series")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Supply a nonnegative integer seed")
    if any(tail[0] >= 1 for tail in (law.jumps.positive_tail, law.jumps.negative_tail)):
        raise ValueError("Conditional centering requires finite GPD tail means")
    values = _verify_library(library, law)
    _dates(market.index, 2014)
    if not np.isfinite(residual_scale) or residual_scale <= 0:
        raise ValueError("Require positive finite residual scale")
    x = market.to_numpy(dtype=float)
    spill, market_z, variance = market_state(x, law.market_sd, preceding_market)
    latent = law.jumps.draw_details(np.random.default_rng(seed), market_z, spill)
    latent.update(
        market=x.copy(), spill=spill, market_z=market_z, prior_market_variance=variance
    )
    indices = np.minimum(
        (latent["uniform_size"] * len(values)).astype(np.int64), len(values) - 1
    )
    latent["body_indices"] = indices
    latent["body_H"] = values[indices]
    flags, probability = latent["tail_flags"], latent["jump_probability"]
    latent["raw_H"] = np.where(flags, latent["tail_raw"], latent["body_H"])
    latent["conditional_mean_H"] = (1 - probability) * library[
        "mean"
    ] + probability * latent["tail_mean"]
    latent["innovation_H"] = latent["raw_H"] - latent["conditional_mean_H"]
    for suffix in ("A", "H"):
        pre_log, epsilon = _volatility_path(
            latent[f"innovation_{suffix}"], flags, spill, law.volatility, residual_scale
        )
        latent[f"pre_log_scale_{suffix}"] = pre_log
        latent[f"epsilon_{suffix}"] = epsilon
    if not all(
        np.isfinite(latent[k]).all() for k in ("epsilon_A", "epsilon_H", "innovation_H")
    ):
        raise ArithmeticError("A background is nonfinite")
    return latent


def apply_body_background(
    original,
    law,
    library,
    market,
    request: FamilyRequest,
    *,
    residual_scale,
    preceding_market=(),
    rf=0.0,
):
    """Apply an independent empirical background to explicit published treatments.

    The caller owns paired-control generation and admission. Existing paired
    draw conventions and provenance are preserved for historical comparisons.
    """
    original.verify()
    if original.family_id != request.family_id:
        raise ValueError("Treatment and background family identities differ")
    if set(original.path_manifest.mechanism) != set(request.path_ids):
        raise ValueError("Treatment delivery differs from requested mechanisms")
    x = market.to_numpy(dtype=float)
    if not market.index.equals(original.history.calendar.sessions):
        raise ValueError("Treatment and background calendars differ")
    original_market = (
        original.history.at_session_closes()
        .drop_duplicates("session")
        .set_index("session")
        .reindex(market.index)
        .market_excess.to_numpy(dtype=float)
    )
    if not np.array_equal(x, original_market):
        raise ValueError("Treatment and background market returns differ")
    entropy = _hash(int(request.seed), request.family_id)
    latent = draw_body_background(
        law,
        library,
        market,
        seed=int(entropy, 16),
        residual_scale=residual_scale,
        preceding_market=preceding_market,
    )
    flags = latent["tail_flags"]
    calendar = original.history.calendar
    sessions = calendar.sessions
    common_market = pd.DataFrame(
        {
            "session": sessions,
            "excess_return": x,
            "status": "observed",
            "available_at": sessions,
        }
    )
    observed = original.history.at_session_closes().set_index(["series_id", "session"])
    stocks, truths, lives = [], [], []
    generation = sha256(
        _hash(
            DGP_ID,
            DGP_VERSION,
            library["library_id"],
            original.generation_id,
            dict(request.path_ids),
            "shared-size-uniform-empirical-inverse-cdf",
        ).encode()
    )
    for key in sorted(latent):
        generation.update(key.encode())
        generation.update(np.asarray(latent[key], dtype="<f8").tobytes())
    for life in original.path_manifest.sort_values("mechanism").itertuples(index=False):
        truth = (
            original.truth.loc[original.truth.series_id.eq(life.series_id)]
            .sort_values("session")
            .copy()
        )
        reproduced = stock_return(
            truth.true_beta.to_numpy() * x
            + truth.residual_multiplier.to_numpy() * latent["epsilon_A"]
            + truth.additive_shock.to_numpy(),
            rf,
        )
        expected = (
            observed.loc[life.series_id].reindex(sessions).stock_excess.to_numpy()
        )
        if not np.array_equal(reproduced, expected):
            raise ArithmeticError(
                "A observations do not exactly match the public fixed family"
            )
        sid = _hash("empirical-body-path", library["library_id"], life.series_id)
        y = stock_return(
            truth.true_beta.to_numpy() * x
            + truth.residual_multiplier.to_numpy() * latent["epsilon_H"]
            + truth.additive_shock.to_numpy(),
            rf,
        )
        stocks.append(
            common_market.assign(series_id=sid, excess_return=y, is_terminal=False)
        )
        truth["series_id"] = sid
        truth.attrs = {}
        truths.append(truth)
        lives.append(
            {
                "series_id": sid,
                "family_id": request.family_id,
                "mechanism": life.mechanism,
                "first_session": life.first_session,
                "first_signal_session": life.first_signal_session,
                "last_session": life.last_session,
                "clock_id": calendar.clock_id,
            }
        )
        generation.update(sid.encode())
        generation.update(y.astype("<f8").tobytes())
        for field in COPIED_FIELDS:
            generation.update(field.encode())
            generation.update(truth[field].to_numpy(dtype="<f8").tobytes())
    history = prepare_observations(
        calendar,
        sorted(row["series_id"] for row in lives),
        pd.concat(stocks, ignore_index=True),
        common_market,
        market_id=original.history.market_id,
    )
    candidate = SimulationOutput(
        history,
        pd.concat(truths, ignore_index=True),
        generation.hexdigest(),
        pd.DataFrame(lives),
        request.family_id,
        dgp_id=DGP_ID,
        dgp_version=DGP_VERSION,
        innovation_group_id=original.innovation_group_id,
    )
    candidate.verify()
    audit = {
        "family_id": request.family_id,
        "innovation_group_id": original.innovation_group_id,
        "library_id": library["library_id"],
        "body_mean": library["mean"],
        "body_variance": library["variance"],
        "body_quantile_source": "A JumpLaw size uniform; empirical index floor(u*n)",
        "conditional_mean_rule": "(1-p)*empirical_body_mean + p*conditional_signed_tail_mean",
        "tail_flag_rule": "A original latent JumpLaw flags, never a post-centering threshold",
        "background_jump_count": int(flags.sum()),
        "copied_interventions": list(COPIED_FIELDS),
        "A_generation_id": original.generation_id,
        "H_generation_id": candidate.generation_id,
        "A_observations_exact": True,
        "A_background_exact": True,
        "A_innovation_reconstruction_max_error": float(
            np.max(
                np.abs(latent["reconstructed_innovation_A"] - latent["innovation_A"])
            )
        ),
        "A_innovation_reconstruction_tolerance": {"rtol": 2e-14, "atol": 2e-14},
        "truth_beta_meaning": "Shared structural coefficient before the nonlinear return map",
    }
    return {"A": original, "H": candidate, "audit": audit, "latent": latent}


@dataclass(frozen=True)
class EmpiricalBodyFamily:
    """Standalone hybrid; native O scale/admission use its own background.

    This native-treatment version is distinct from the archived fixed-treatment
    paired experiment. Neither entry calls FixedMarketFamily.
    """

    law: object
    library: dict
    market: pd.Series
    base_beta: float
    residual_scale: float
    onset: int
    previous_session: object
    preceding_market: tuple = ()
    rf: float = 0.0

    def __call__(self, *, family_id, path_ids, seed):
        request = FamilyRequest(family_id, seed, path_ids)
        calendar = TradingCalendar(
            self.market.index, previous_session=self.previous_session
        )
        if len(set(request.path_ids.values())) != len(request.path_ids):
            raise ValueError("Path tokens must be distinct")
        if not np.isfinite([self.base_beta, self.rf]).all():
            raise ValueError("Finite beta and risk-free return required")
        entropy = _hash(int(seed), family_id)
        latent = draw_body_background(
            self.law,
            self.library,
            self.market,
            seed=int(entropy, 16),
            residual_scale=self.residual_scale,
            preceding_market=self.preceding_market,
        )
        x, epsilon = self.market.to_numpy(dtype=float), latent["epsilon_H"]
        if (x + self.rf < -1).any():
            raise ValueError("Invalid market return")
        paths = paired_paths(
            x,
            epsilon,
            self.base_beta,
            latent["tail_flags"],
            self.onset,
            self.law.marks,
            np.random.default_rng(int(_hash(entropy, "native-interventions"), 16)),
            self.rf,
        )
        sessions = calendar.sessions
        market = pd.DataFrame(
            dict(
                session=sessions,
                excess_return=x,
                status="observed",
                available_at=sessions,
            )
        )
        stocks, truths, lives = [], [], []
        generation = sha256(
            _hash(
                self.law.fit_id,
                self.library["library_id"],
                entropy,
                calendar.clock_id,
                self.base_beta,
                self.residual_scale,
                list(self.preceding_market),
                self.onset,
                self.rf,
                "native-treatments/v1",
            ).encode()
        )
        generation.update(x.astype("<f8").tobytes())
        for kind, token in sorted(request.path_ids.items()):
            path = paths[kind]
            sid = _hash("empirical-body-native", entropy, token)
            y = stock_return(
                path.beta * x
                + path.residual_multiplier * epsilon
                + path.additive_shock,
                self.rf,
            )
            stocks.append(
                market.assign(series_id=sid, excess_return=y, is_terminal=False)
            )
            truth = pd.DataFrame(
                dict(
                    series_id=sid,
                    session=sessions,
                    family_id=family_id,
                    mechanism=kind,
                    true_beta=path.beta,
                    beta_jump=path.beta_jump,
                    additive_shock=path.additive_shock,
                    residual_multiplier=path.residual_multiplier,
                    shock_start=path.shock_start,
                    is_warmup=np.arange(len(x)) < self.onset,
                )
            )
            truths.append(truth)
            lives.append(
                dict(
                    series_id=sid,
                    family_id=family_id,
                    mechanism=kind,
                    first_session=sessions[0],
                    first_signal_session=sessions[self.onset],
                    last_session=sessions[-1],
                    clock_id=calendar.clock_id,
                )
            )
            generation.update(sid.encode())
            generation.update(y.astype("<f8").tobytes())
            for field in COPIED_FIELDS:
                generation.update(truth[field].to_numpy(dtype="<f8").tobytes())
        history = prepare_observations(
            calendar,
            sorted(v["series_id"] for v in lives),
            pd.concat(stocks),
            market,
            market_id="fixed-real-SPY",
        )
        return SimulationOutput(
            history,
            pd.concat(truths),
            generation.hexdigest(),
            pd.DataFrame(lives),
            family_id,
            dgp_id=DGP_ID,
            dgp_version="stock-day-body/native-treatments/v1",
            innovation_group_id="empirical-body/" + entropy,
        )
