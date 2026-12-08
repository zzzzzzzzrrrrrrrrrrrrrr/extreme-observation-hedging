"""Bounded orchestration for the experimental joint-FHS background screen.

The candidate is not promoted to a production simulation method by this study.
Imports do not read observations, generate paths, or write artifacts.
"""

from dataclasses import asdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.real_data import load_study_observations
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference
from hedging.simulation.methods.fixed_market import market_state
from hedging.simulation.methods.fixed_market.independent import (
    draw_independent_background as draw_fixed_background,
)
from hedging.simulation.methods.fixed_market.interventions import stock_return
from hedging.simulation.methods.hybrid.joint_fhs import (
    background_inputs,
    draw_joint_background,
    make_libraries,
)

from fullstack_experiment import REFERENCE, approved_protocol, write_json
from hybrid_diagnostics import diagnose_group, summarize_background


SPY = 84398
SELECTION = PairSelection(
    stock_terminal=False,
    stock_unknown=False,
    market_terminal=False,
    market_unknown=False,
)


def draw_independent_background(
    library,
    market,
    law,
    *,
    seed,
    preceding_market=(),
    anchor_scales=None,
    focal_background=None,
):
    """Pair the fixed control with the validated FHS library's identity and scales."""
    x, _, scales, _, _, _ = background_inputs(
        library, market, law, seed, preceding_market, anchor_scales
    )
    draw = draw_fixed_background(
        x,
        law,
        scales,
        seed=seed,
        preceding_market=preceding_market,
        focal_background=focal_background,
    )
    return {
        "library_id": library["library_id"],
        "focus_id": library["focus_id"],
        "members": tuple(library["members"]),
        "market_sessions": market.index.copy(),
        **draw,
    }


def protocol():
    """Freeze the approved candidate and the conditional downstream continuation."""
    downstream = approved_protocol()
    downstream["master_seed"] = 2026120820
    return {
        "experiment_id": "joint-fhs-background-development-20261208-v1",
        "master_seed": 2026120820,
        "candidates": {
            "A": "existing fixed independent backgrounds",
            "H": "joint FHS L=1 with frozen causal ScoreVol",
        },
        "fit_dates": ["2006-01-01", "2009-12-31"],
        "grouping": {
            "size": 10,
            "min_training_residuals": 200,
            "min_common_dates": 252,
            "ranking": "descending signed raw training residual Pearson correlation; stock ID breaks ties",
            "selection": "greedy common-date support; freeze eligible focuses before uniform sampling",
            "centering": "column mean over the exact common source dates; no variance renormalization",
        },
        "background": {
            "groups": 128,
            "warmup": 252,
            "score_year": 2010,
            "block_length": 1,
            "anchors": "uniform eligible anchor per member; if none, training residual SD and median finite training beta_after",
            "rf": 0.0,
            "initial_state": "frozen ScoreVol location; lagged market state uses preceding 20 available market returns",
            "interventions": "none; N means no added intervention, not a known mechanism-free real sample",
            "reference": asdict(REFERENCE),
            "missingness": "same real admissible stock/market mask applied before EW for A/H; real and simulated EW share 252-session initialization",
            "min_pairs": 60,
            "acf": "absolute raw EW pre-update residual, lags 1/5/20; distinct from previous standardized-residual ACF",
            "pressure": "frozen contemporaneous market_z <= JumpLaw market_cut; each stock needs >=60 total observations and >=1 in each regime",
            "support": "frozen real-only scoreability; retain all planned groups in bootstrap; report supported groups per metric",
        },
        "gate": {
            "primary": "H minus A correlation RMSE error 95% upper bound < 0",
            "guardrails": "stop on any prespecified error difference 95% lower bound > 0 or failed numerical/protocol checks",
            "inconclusive": "undefined critical interval, candidate degeneration on real support, or no established correlation improvement",
            "interpretation": "a screening gate, not proof of equivalence or overall simulator superiority; no multiplicity correction",
        },
        "inference": {
            "draws": 999,
            "confidence": 0.95,
            "unit": "independent generated joint group",
            "conditional_on": "fixed 2010 observations and market, frozen grouping/library/law",
        },
        "continuation": {
            "condition": "background gate proceed_to_downstream only",
            "design": "refit A and H separately; evaluate both models on both matched A/H environments and full-cohort real 2011",
            "interventions": "copy actual A beta, O additive/reversal and V multiplier arrays to H; shared market and start",
            "rejection": "paired A/H reject on focal A OnsetCollision only, without replacement; no neighbor rejection",
            "focal_only": True,
            "protocol": downstream,
        },
        "access": "bounded observation reads through 2010 for this stage; 2011 only if continuation runs; 2015–2025 unused; no physical isolation claim",
        "limitations": [
            "Empirical innovations have finite support and unknown latent real labels.",
            "Independent L=1 dates may lose current-market conditional tails.",
            "Frozen ScoreVol may have different score expectation under FHS.",
            "The return floor changes conditional mean and the economic meaning of structural beta.",
            "A fixed 2010 market/reference is not 128 independent real years.",
        ],
    }


def seed_for(master, *parts):
    payload = json.dumps([int(master), *parts], sort_keys=True).encode()
    return int.from_bytes(sha256(payload).digest()[:8], "big")


def load_background_observations(study_directory, market):
    """Read only 2006--2010 observations plus bounded predecessor metadata."""
    study = Path(study_directory)
    selected = market.loc["2006-01-01":"2010-12-31"]
    if (
        selected.empty
        or selected.index[0].year != 2006
        or selected.index[-1].year != 2010
    ):
        raise ValueError("Require the complete permitted 2006--2010 market clock")
    prior = pd.read_parquet(
        study / "daily",
        columns=["permno", "dlycaldt"],
        filters=[
            ("dlycaldt", ">=", date(2005, 12, 1)),
            ("dlycaldt", "<", date(2006, 1, 1)),
            ("permno", "=", SPY),
        ],
    )
    previous = pd.to_datetime(prior.dlycaldt)
    if (
        previous.empty
        or not previous.between("2005-12-01", "2005-12-31").all()
        or not prior.permno.eq(SPY).all()
    ):
        raise ValueError("Invalid bounded predecessor query")
    calendar = TradingCalendar(selected.index, previous_session=previous.max())
    prepared = load_study_observations(study, calendar=calendar, rf_unit="decimal")
    history = prepared.history
    if len(history.series_ids) != 500 or history.market_id != SPY:
        raise ValueError("Retain the original complete 500-stock cohort")
    facts = history.at_session_closes()
    actual_market = (
        facts.drop_duplicates("session")
        .set_index("session")
        .market_excess.reindex(selected.index)
    )
    if not np.allclose(actual_market, selected, atol=1e-12, rtol=1e-12):
        raise ValueError("Frozen and bounded real market returns disagree")
    digest = sha256(b"hybrid-real-bounded-2006-2010/v1")
    digest.update(calendar.clock_id.encode())
    digest.update(
        pd.util.hash_pandas_object(facts, index=False).to_numpy(dtype="<u8").tobytes()
    )
    audit = {
        "source_id": digest.hexdigest(),
        "first": str(selected.index[0]),
        "last": str(selected.index[-1]),
        "stocks": len(history.series_ids),
        "rows": len(facts),
        "rf_unit": "decimal",
        "predecessor_query": ["2005-12-01", "2005-12-31"],
    }
    return history, audit


def reference_rows(history, settings):
    result = estimate_reference(
        history,
        settings,
        residual_selection=SELECTION,
        update_selection=SELECTION,
        start=history.calendar.sessions[0],
        end=history.calendar.sessions[-1],
    )
    rows = result.rows
    rows["standardized_residual"] = rows.residual / rows.scale_before.where(
        rows.scale_before.gt(0)
    )
    return rows


def freeze_background_design(history, law, anchors, market, verified, output, spec):
    """Fit only the training reference, then freeze all 128 requests and libraries."""
    output = Path(output)
    train = history.restrict(
        start=market.loc["2006":"2009"].index[0],
        end=market.loc["2006":"2009"].index[-1],
    )
    fit_settings = ReferenceSettings(**verified["manifest"]["reference"])
    rows = reference_rows(train, fit_settings)
    residual = rows.pivot(
        index="session", columns="series_id", values="residual"
    ).reindex(market.loc["2006":"2009"].index)
    libraries, audit = make_libraries(
        residual,
        market.loc["2006":"2009"],
        law,
        sorted(anchors.series_id.unique()),
        group_size=spec["grouping"]["size"],
        min_common=spec["grouping"]["min_common_dates"],
    )
    audit.to_parquet(output / "group-eligibility.parquet", index=False)
    if not libraries:
        raise ValueError("No eligible joint library; preserve the eligibility audit")
    with (output / "libraries.pkl").open("wb") as stream:
        pickle.dump(libraries, stream, protocol=pickle.HIGHEST_PROTOCOL)
    fallback_beta = (
        rows.loc[np.isfinite(rows.beta_after)].groupby("series_id").beta_after.median()
    )
    anchor_groups = dict(tuple(anchors.groupby("series_id", sort=True)))
    requests, member_rows = [], []
    focuses = np.asarray(sorted(libraries))
    for number in range(spec["background"]["groups"]):
        group_id = f"background-{number:04d}"
        rng = np.random.default_rng(seed_for(spec["master_seed"], "grouping", group_id))
        focus = int(rng.choice(focuses))
        library = libraries[focus]
        requests.append(
            {
                "group_id": group_id,
                "focus_id": focus,
                "library_id": library["library_id"],
                "A_seed": seed_for(spec["master_seed"], "A-background", group_id),
                "H_seed": seed_for(spec["master_seed"], "H-background", group_id),
            }
        )
        for position, stock in enumerate(library["members"]):
            choices = anchor_groups.get(stock)
            if choices is not None:
                anchor = choices.iloc[rng.integers(len(choices))]
                beta, scale, session = (
                    float(anchor.beta_after),
                    float(anchor.residual_sd),
                    anchor.session,
                )
                origin = "frozen_anchor"
            else:
                beta, scale, session = (
                    float(fallback_beta.loc[stock]),
                    float(library["training_scales"][position]),
                    pd.NaT,
                )
                origin = "training_only_fallback"
            member_rows.append(
                {
                    "group_id": group_id,
                    "series_id": stock,
                    "position": position,
                    "beta": beta,
                    "scale": scale,
                    "anchor_session": session,
                    "origin": origin,
                }
            )
    requests, member_rows = pd.DataFrame(requests), pd.DataFrame(member_rows)
    requests.to_parquet(output / "requests.parquet", index=False)
    member_rows.to_parquet(output / "member-parameters.parquet", index=False)
    write_json(
        output / "design.json",
        {
            "fit_reference": asdict(fit_settings),
            "anchor_focus_count": anchors.series_id.nunique(),
            "eligible_focus_count": len(libraries),
            "excluded_focus_count": anchors.series_id.nunique() - len(libraries),
            "training_sessions": len(residual),
            "groups": len(requests),
            "group_size": spec["grouping"]["size"],
            "neighbor_anchor_fallbacks": int(
                member_rows.origin.ne("frozen_anchor").sum()
            ),
            "law_id": law.sha256
            if hasattr(law, "sha256")
            else verified["manifest"]["law"],
        },
    )
    return libraries, requests, member_rows


def synthetic_history(calendar, members, returns, real_facts, market):
    """Apply real admissibility before EW without converting missing returns to zero."""
    grid = pd.MultiIndex.from_product(
        [calendar.sessions, members], names=["session", "series_id"]
    )
    facts = real_facts.set_index(["session", "series_id"]).reindex(grid).reset_index()
    admissible = facts.paired_return_available & SELECTION.mask(facts)
    stock = facts[["series_id", "session"]].copy()
    stock["excess_return"] = np.asarray(returns).reshape(-1)
    stock["excess_return"] = stock.excess_return.where(admissible)
    stock["status"] = np.where(admissible, "observed", "missing")
    stock["available_at"] = stock.session
    stock["is_terminal"] = False
    market_rows = pd.DataFrame(
        {
            "session": calendar.sessions,
            "excess_return": market.reindex(calendar.sessions).to_numpy(),
            "status": "observed",
            "available_at": calendar.sessions,
            "is_terminal": False,
        }
    )
    return prepare_observations(
        calendar, members, stock=stock, market=market_rows, market_id=SPY
    )


def run_background_screen(
    history, law, market, libraries, requests, members, output, spec
):
    """Generate the frozen requests, score 2010, and apply the declared gate."""
    output = Path(output)
    scored = market.index[market.index.year == spec["background"]["score_year"]]
    first = market.index.get_loc(scored[0]) - spec["background"]["warmup"]
    if first < 1:
        raise ValueError(
            "The background screen needs its declared warmup and predecessor"
        )
    window = market.iloc[first : market.index.get_loc(scored[-1]) + 1]
    calendar = TradingCalendar(window.index, previous_session=market.index[first - 1])
    real_history = history.restrict(start=window.index[0], end=window.index[-1])
    real_facts = real_history.at_session_closes()
    real_reference = reference_rows(real_history, REFERENCE)
    real_reference = real_reference.loc[
        real_reference.session.isin(scored),
        ["series_id", "session", "residual", "standardized_residual"],
    ]
    real_reference.to_parquet(output / "real-reference.parquet", index=False)
    preceding = market.iloc[max(0, first - 20) : first].to_numpy()
    _, market_z, _ = market_state(window.to_numpy(), law.market_sd, preceding)
    pressure = pd.Series(market_z <= law.jumps.market_cut, index=window.index).reindex(
        scored
    )
    write_json(
        output / "diagnostic-calendar.json",
        {
            "warmup_first": str(window.index[0]),
            "warmup_sessions": spec["background"]["warmup"],
            "score_first": str(scored[0]),
            "score_last": str(scored[-1]),
            "score_sessions": len(scored),
            "pressure_sessions": int(pressure.sum()),
            "market_cut": law.jumps.market_cut,
            "clock_id": calendar.clock_id,
        },
    )
    artifact_dir = output / "backgrounds"
    artifact_dir.mkdir(exist_ok=False)
    metric_frames, coverage_frames, numerical, latent = [], [], [], []
    fields = ["series_id", "session", "residual", "standardized_residual"]
    for number, request in enumerate(requests.to_dict("records")):
        group_id = request["group_id"]
        library = libraries[request["focus_id"]]
        parameters = members.loc[members.group_id.eq(group_id)].sort_values("position")
        if tuple(parameters.series_id) != library["members"]:
            raise ValueError("Frozen parameter order differs from the joint library")
        draws = {
            "A": draw_independent_background(
                library,
                window,
                law,
                seed=request["A_seed"],
                preceding_market=preceding,
                anchor_scales=parameters.scale.to_numpy(),
            ),
            "H": draw_joint_background(
                library,
                window,
                law,
                seed=request["H_seed"],
                preceding_market=preceding,
                anchor_scales=parameters.scale.to_numpy(),
            ),
        }
        frames = {
            "real": real_reference.loc[
                real_reference.series_id.isin(library["members"])
            ].copy()
        }
        for method, draw in draws.items():
            raw = (
                window.to_numpy()[:, None] * parameters.beta.to_numpy()[None, :]
                + draw["epsilon"]
            )
            mapped = stock_return(raw, spec["background"]["rf"])
            simulated = synthetic_history(
                calendar, library["members"], mapped, real_facts, window
            )
            reference = reference_rows(simulated, REFERENCE)
            frames[method] = reference.loc[
                reference.session.isin(scored), fields
            ].copy()
            frames[method].to_parquet(
                artifact_dir / f"{group_id}-{method}-reference.parquet", index=False
            )
            expected_mask = (
                real_facts.loc[real_facts.series_id.isin(library["members"])]
                .set_index(["series_id", "session"])
                .sort_index()
            )
            actual_mask = (
                simulated.at_session_closes()
                .set_index(["series_id", "session"])
                .sort_index()
            )
            checks = {
                f"{method}_finite_draws": all(
                    np.isfinite(draw[field]).all()
                    for field in ("epsilon", "innovations", "pre_log_scales")
                ),
                f"{method}_finite_mapped_returns": np.isfinite(mapped).all(),
                f"{method}_return_floor": (
                    mapped + spec["background"]["rf"] > -1
                ).all(),
                f"{method}_calendar": simulated.calendar.clock_id == calendar.clock_id,
                f"{method}_real_admissibility_mask": np.array_equal(
                    actual_mask.paired_return_available.to_numpy(),
                    SELECTION.mask(expected_mask).to_numpy(),
                ),
            }
            numerical.extend(
                {"group_id": group_id, "check": key, "passed": bool(value)}
                for key, value in checks.items()
            )
            selected = window.index.isin(scored)
            f = draw["pre_log_scales"][selected]
            scores = np.where(
                draw["tail_flags"][selected],
                0,
                law.volatility.score(draw["innovations"][selected]),
            )
            latent.append(
                {
                    "group_id": group_id,
                    "method": method,
                    "mapping_fraction": float(
                        np.mean(raw[selected] + spec["background"]["rf"] < -0.95)
                    ),
                    "mean_mapping_shift": float(
                        np.mean(mapped[selected] - raw[selected])
                    ),
                    "mean_volatility_score": float(np.mean(scores)),
                    "mean_log_state": float(np.mean(f)),
                    "min_log_state": float(np.min(f)),
                    "max_log_state": float(np.max(f)),
                    "log_state_end_minus_score_start": float(np.mean(f[-1] - f[0])),
                }
            )
            np.savez_compressed(
                artifact_dir / f"{group_id}-{method}.npz",
                epsilon=draw["epsilon"],
                innovations=draw["innovations"],
                pre_log_scales=draw["pre_log_scales"],
                tail_flags=draw["tail_flags"],
                source_indices=np.asarray(
                    [] if draw["source_indices"] is None else draw["source_indices"]
                ),
                raw_returns=raw,
                mapped_returns=mapped,
            )
        numerical.append(
            {
                "group_id": group_id,
                "check": "centered_library",
                "passed": bool(
                    np.allclose(
                        library["innovations"].mean(axis=0), 0, atol=1e-12, rtol=0
                    )
                ),
            }
        )
        diagnostic = diagnose_group(
            group_id,
            frames,
            scored,
            pressure,
            min_pairs=spec["background"]["min_pairs"],
        )
        metric_frames.append(diagnostic["metrics"])
        coverage_frames.append(diagnostic["coverage"])
        numerical.extend(diagnostic["checks"].to_dict("records"))
        if (number + 1) % 16 == 0:
            print(
                f"Completed {number + 1}/{len(requests)} fixed A/H background pairs",
                flush=True,
            )
    metrics, coverage = (
        pd.concat(metric_frames, ignore_index=True),
        pd.concat(coverage_frames, ignore_index=True),
    )
    checks = pd.DataFrame(numerical)
    metrics.to_parquet(output / "group-metrics.parquet", index=False)
    coverage.to_parquet(output / "metric-coverage.parquet", index=False)
    checks.to_parquet(output / "numerical-checks.parquet", index=False)
    pd.DataFrame(latent).to_parquet(output / "latent-diagnostics.parquet", index=False)
    summary = summarize_background(
        metrics,
        numerical_checks=checks,
        draws=spec["inference"]["draws"],
        confidence=spec["inference"]["confidence"],
        seed=seed_for(spec["master_seed"], "background-bootstrap"),
    )
    summary["comparisons"].to_parquet(output / "paired-errors.parquet", index=False)
    summary["intervals"].to_csv(output / "background-comparison.csv", index=False)
    write_json(output / "background-gate.json", summary["gate"])
    return summary
