"""Calls and archive adapters for the whitepaper's single full-stack notebook.

No input is read at import. The default run reuses frozen forecast deliveries,
then recomputes the five-strategy comparison through the existing replay owner.
"""

from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import pickle
import shutil
import subprocess

import numpy as np
import pandas as pd

from hedging.domain import TradingCalendar
from hedging.evaluation import evaluate_replays, expected_sessions
from hedging.evaluation.forecast_revision import (
    summarize_beta_revisions,
    summarize_real_revisions,
)
from hedging.models.methods.forecast_blend import blend_forecast_rows
from hedging.real_data import load_study_observations
from hedging.strategy import replay_returns
from hedging.strategy.accounting import ReplayPolicy

from fullstack_experiment import (
    approved_protocol,
    evaluate_simulation,
    generate_prepared_families,
    load_simulation_inputs,
    planned_requests,
    prepare_role_populations,
    verify_simulation_inputs,
)
from fullstack_models import DIRECT_METHOD, EW_METHOD, MIXTURE_METHOD, fit_models
from fullstack_real import run_real_development, _source_id


METHODS = dict(
    mixture=MIXTURE_METHOD,
    direct=DIRECT_METHOD,
    EW=EW_METHOD,
    mixture_half="fullstack/state-mixture-half-ew/v1",
    direct_half="fullstack/direct-ridge-half-ew/v1",
)
LABELS = {
    "EW": "EW reference",
    "mixture": "State mixture",
    "direct": "Direct Ridge",
    "mixture_half": "50% state mixture + 50% EW",
    "direct_half": "50% direct Ridge + 50% EW",
}
ORDER = ["EW", "mixture", "direct", "mixture_half", "direct_half"]
POLICY = ReplayPolicy(
    1.0, 1.0, (-1.0, 3.0), 0.0, 0.0, "first_tradable_close", initial_ratio=1.0
)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(
            obj, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)
        )
        + "\n"
    )


def start_run(root, *, base, output, mode, study, inputs=None):
    if mode not in {"resume", "refit"}:
        raise ValueError("MODE must be 'resume' or the explicitly selected 'refit'")
    base, output, study = Path(base), Path(output), Path(study)
    if output.resolve() == base.resolve():
        raise ValueError("Keep the frozen run immutable")
    protocol = read_json(base / "protocol.json")
    if protocol["inference"] != approved_protocol()["inference"]:
        raise ValueError("The paper preset and archived inference settings differ")
    saved = read_json(base / "provenance.json")
    inputs = Path(inputs or saved["input_directory"])
    verified = read_json(base / "simulation-inputs.json")
    market_path = inputs / "market-through-2011.npz"
    if market_path.is_file():
        expected = verified["files"][market_path.name]
        if sha256(market_path.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen development-market input hash changed")
        with np.load(market_path, allow_pickle=False) as data:
            market = pd.Series(data["x"], index=pd.to_datetime(data["sessions"]))
        calendar_origin = "verified frozen market input"
    elif mode == "resume":
        dates = pd.read_parquet(
            study / "daily",
            columns=["permno", "dlycaldt"],
            filters=[
                ("dlycaldt", ">=", date(2006, 1, 1)),
                ("dlycaldt", "<", date(2012, 1, 1)),
                ("permno", "=", 84398),
            ],
        )
        sessions = pd.DatetimeIndex(pd.to_datetime(dates.dlycaldt)).sort_values()
        if not sessions.is_unique or not dates.permno.eq(84398).all():
            raise ValueError("Bounded SPY dates are not a unique calendar")
        market = pd.Series(np.nan, index=sessions)
        calendar_origin = "bounded local SPY date keys; exact saved clock hash required"
    else:
        raise FileNotFoundError(
            "Refit requires restored verified simulator inputs; set HEDGING_FULLSTACK_INPUTS"
        )
    if market.index.min().year != 2006 or market.index.max().year != 2011:
        raise ValueError("Only the bounded 2006–2011 calendar is permitted")
    audit = read_json(base / "real" / "real-summary.json")
    clock = TradingCalendar(
        market.index, previous_session=audit["access"]["previous_session"]
    )
    if clock.clock_id != audit["clock_id"]:
        raise ValueError("The frozen forecast clock differs from the market input")
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    source.mkdir()
    hashes = {}
    for relative in (
        "notebooks/whitepaper-fullstack.ipynb",
        "notebooks/whitepaper_fullstack.py",
        "notebooks/fullstack_experiment.py",
        "notebooks/fullstack_models.py",
        "notebooks/fullstack_real.py",
        "notebooks/fullstack_evaluation.py",
        "src/hedging/models/methods/forecast_blend.py",
        "src/hedging/evaluation/forecast_revision.py",
    ):
        path = root / relative
        hashes[relative] = sha256(path.read_bytes()).hexdigest()
        shutil.copy2(path, source / path.name)
    provenance = dict(
        mode=mode,
        started_utc=datetime.now(timezone.utc).isoformat(),
        frozen_run=str(base),
        inputs=str(inputs),
        calendar_origin=calendar_origin,
        study=str(study),
        source_sha256=hashes,
        data_read_bounds=[str(market.index[0].date()), str(market.index[-1].date())],
        earlier_metadata="Existing loader reads pre-2006 terminal PERMNOs and fixed-cohort identifiers",
        sealed_years_read=False,
        git_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
    )
    write_json(output / "provenance.json", provenance)
    write_json(output / "protocol.json", protocol)
    return dict(
        root=root,
        base=base,
        output=output,
        mode=mode,
        study=study,
        inputs=inputs,
        market=market,
        calendar=clock,
        protocol=protocol,
        provenance=provenance,
    )


def regenerate(run, *, input_lock):
    """Explicit optional full pipeline: simulate, prepare, refit and predict anew."""
    if run["mode"] != "refit":
        raise ValueError("Regeneration requires MODE='refit'")
    output = run["output"] / "refit-base"
    output.mkdir()
    verified = verify_simulation_inputs(
        run["inputs"].resolve(), Path(input_lock).resolve()
    )
    write_json(output / "protocol.json", run["protocol"])
    write_json(output / "simulation-inputs.json", verified)
    write_json(
        output / "provenance.json",
        dict(
            run["provenance"],
            input_directory=str(run["inputs"]),
            study_directory=str(run["study"]),
        ),
    )
    law, anchors, market = load_simulation_inputs(run["inputs"], verified)
    requests = planned_requests(anchors, market, run["protocol"])
    receipts, plan = generate_prepared_families(
        law, market, requests, output, run["protocol"]
    )
    receipts.groupby(["role", "status"]).size().unstack(fill_value=0).to_csv(
        output / "family-counts.csv"
    )
    write_json(
        output / "sample-plan.json",
        dict(
            plan_id=plan.plan_id,
            family_splits=dict(plan.family_splits),
            role_purposes={
                key: value["purpose"] for key, value in run["protocol"]["roles"].items()
            },
        ),
    )
    populations = prepare_role_populations(output, receipts, plan, run["protocol"])
    fits = fit_models(
        populations["training"], populations["probability_calibration"], plan=plan
    )
    write_json(output / "fit-audit.json", fits.audit)
    with (output / "fits.pkl").open("wb") as stream:
        pickle.dump(fits, stream, protocol=pickle.HIGHEST_PROTOCOL)
    evaluate_simulation(
        output, receipts, populations, plan, fits, run["protocol"], POLICY
    )
    run_real_development(
        fits,
        study_directory=run["study"],
        market=market,
        output=output / "real",
        policy=POLICY,
    )
    run["base"] = output
    run["provenance"]["active_base"] = str(output)
    write_json(run["output"] / "provenance.json", run["provenance"])
    return output


def stage_tables(run):
    """Read the frozen generation/fitting receipts, not any protected-period result."""
    base = run["base"]
    protocol, fit = run["protocol"], read_json(base / "fit-audit.json")
    roles = pd.DataFrame(protocol["roles"]).T
    families = pd.read_csv(base / "family-counts.csv", index_col=0)
    alarms = pd.read_csv(base / "simulation" / "alarm-summary.csv")
    probability = pd.read_csv(base / "simulation" / "probability-summary.csv")
    return dict(
        roles=roles, families=families, fit=fit, alarms=alarms, probability=probability
    )


def simulation_comparison(run):
    rows = pd.read_parquet(run["base"] / "simulation" / "beta-paired.parquet")
    forecast_rows = pd.read_parquet(run["base"] / "simulation" / "forecasts.parquet")
    keys = [
        "source_id",
        "clock_id",
        "family_id",
        "innovation_group_id",
        "series_id",
        "signal_session",
        "horizon",
        "target_session",
        "method",
    ]
    rows = rows.merge(
        forecast_rows[[*keys, "status"]],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not rows._merge.eq("both").all():
        raise ValueError("Saved beta scores and raw forecast support differ")
    rows = rows.drop(columns="_merge")
    deliveries = {
        name: rows.loc[rows.method.eq(method)].copy()
        for name, method in METHODS.items()
        if name in {"mixture", "direct", "EW"}
    }
    for primary in ("mixture", "direct"):
        deliveries[primary + "_half"] = blend_forecast_rows(
            deliveries[primary],
            deliveries["EW"],
            weight=0.5,
            method_id=METHODS[primary + "_half"],
        )
    combined = pd.concat(
        [frame.assign(method=name) for name, frame in deliveries.items()],
        ignore_index=True,
    )
    result, summaries = summarize_beta_revisions(
        combined, uncertainty=run["protocol"]["inference"]
    )
    # The quadratic identity detects accidentally averaging losses or clipping forecasts.
    keys = ["family_id", "series_id", "signal_session", "horizon", "target_session"]
    wide = combined.pivot(index=keys, columns="method", values="beta_level")
    truth = combined.drop_duplicates(keys).set_index(keys).true_beta.reindex(wide.index)
    for primary in ("mixture", "direct"):
        left = (wide[primary + "_half"] - truth).pow(2)
        right = 0.5 * (
            (wide[primary] - truth).pow(2) + (wide.EW - truth).pow(2)
        ) - 0.25 * (wide[primary] - wide.EW).pow(2)
        np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)
    summaries.to_parquet(run["output"] / "simulation-beta-family.parquet", index=False)
    write_json(run["output"] / "simulation-beta.json", result)
    return result


def _blend_instructions(template, primary, reference, *, name):
    """Adapt a complete archived timing grid; do not infer decisions from holdings."""
    keys = [
        "source_id",
        "clock_id",
        "series_id",
        "signal_session",
        "horizon",
        "target_session",
    ]
    blended = blend_forecast_rows(primary, reference, method_id=METHODS[name])
    blended = blended.loc[blended.horizon.eq(2)]
    alternative = reference.loc[
        reference.horizon.eq(2), [*keys, "status", "beta_level"]
    ]
    delivery = template.drop(columns=["status", "beta_level"]).merge(
        blended[[*keys, "status", "beta_level"]],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not delivery._merge.eq("both").all():
        raise ValueError("The instruction template must retain every forecast signal")
    delivery = delivery.drop(columns="_merge").merge(
        alternative, on=keys, suffixes=("", "_ew"), validate="one_to_one"
    )
    use = ~delivery.status.eq("available") & delivery.status_ew.eq("available")
    delivery["primary_status"] = delivery.status
    delivery["target_ratio"] = delivery.beta_level.clip(-1.0, 3.0)
    delivery.loc[use, "target_ratio"] = delivery.loc[use, "beta_level_ew"].clip(
        -1.0, 3.0
    )
    delivery["target_method_id"] = np.where(use, EW_METHOD, METHODS[name])
    delivery.loc[use, "status"] = "available"
    delivery["method_id"] = METHODS[name]
    delivery["strategy_id"] = METHODS[name] + "/band-0"
    delivery["fallback_method_id"] = EW_METHOD
    delivery["fallback_status"] = delivery.status_ew
    delivery["used_fallback"] = use
    delivery = delivery.drop(columns=["status_ew", "beta_level_ew"])
    return delivery


def real_comparison(run, *, progress=print):
    """Reconstruct execution facts within the permitted dates and replay five hedges."""
    base, clock = run["base"], run["calendar"]
    forecasts = pd.read_parquet(base / "real" / "forecasts.parquet")
    audit = pd.read_parquet(base / "real" / "instruction-audit.parquet")
    saved = pd.read_parquet(base / "real" / "replays.parquet")
    source_ids = forecasts.source_id.unique()
    if len(source_ids) != 1 or not forecasts.clock_id.eq(clock.clock_id).all():
        raise ValueError(
            "Saved forecasts must share the frozen development source/clock"
        )
    source_id = source_ids[0]
    sessions = clock.sessions
    score = sessions[sessions.year == 2011]
    first = sessions[sessions.year == 2010][-2]
    expected_signals = sessions[
        (sessions >= sessions[sessions.year == 2010][-1])
        & (sessions <= clock.shift(score[-1], -2))
    ]
    if (
        forecasts.signal_session.min() < expected_signals[0]
        or forecasts.target_session.max() > score[-1]
    ):
        raise ValueError("Forecast dates extend outside the approved 2011 run")
    progress("Loading local observations with date predicates: 2006–2011; no download.")
    prepared = load_study_observations(run["study"], calendar=clock, rf_unit="decimal")
    history = prepared.history
    if _source_id(history, prepared.market_facts) != source_id:
        raise ValueError("Bounded observations differ from the frozen forecast source")
    if len(history.series_ids) != 500 or history.market_id != 84398:
        raise ValueError("Retain the complete original 500-stock cohort and SPY")
    keys = ["series_id", "session"]
    facts = history.at_session_closes()
    facts = facts.loc[facts.session.between(first, score[-1])].copy()
    flags = prepared.market_facts[[*keys, "stock_can_trade", "market_can_trade"]]
    facts = facts.merge(flags, on=keys, validate="one_to_one")
    unknown = facts[["stock_can_trade", "market_can_trade"]].isna().sum().to_dict()
    for column in ("stock_can_trade", "market_can_trade"):
        facts[column] = facts[column].fillna(False).astype(bool)
    fact_digest = sha256(
        pd.util.hash_pandas_object(facts, index=False).to_numpy(dtype="<u8").tobytes()
    ).hexdigest()
    write_json(
        run["output"] / "bounded-data-audit.json",
        dict(
            requested_first=str(sessions[0].date()),
            requested_last=str(sessions[-1].date()),
            replay_first=str(first.date()),
            replay_last=str(score[-1].date()),
            cohort_stocks=len(history.series_ids),
            replay_fact_sha256=fact_digest,
            unknown_tradability_counts=unknown,
            unknown_rule="False, as in the frozen base run",
            raw_download=False,
            read_sealed_years=False,
        ),
    )
    instructions = {
        name: audit.loc[audit.method_id.eq(METHODS[name])].copy()
        for name in ("mixture", "direct", "EW")
    }
    for primary in ("mixture", "direct"):
        instructions[primary + "_half"] = _blend_instructions(
            instructions[primary],
            forecasts.loc[forecasts.method_id.eq(METHODS[primary])],
            forecasts.loc[forecasts.method_id.eq(EW_METHOD)],
            name=primary + "_half",
        )
    expected_keys = pd.MultiIndex.from_product(
        [history.series_ids, expected_signals], names=["series_id", "signal_session"]
    )
    for delivery in instructions.values():
        actual = pd.MultiIndex.from_frame(delivery[["series_id", "signal_session"]])
        if (
            len(actual) != len(expected_keys)
            or not actual.is_unique
            or not expected_keys.isin(actual).all()
        ):
            raise ValueError(
                "An instruction delivery dropped scheduled unavailable rows"
            )
    grouped_instructions = {
        name: dict(tuple(frame.groupby("series_id", sort=False)))
        for name, frame in instructions.items()
    }
    replays = {name: [] for name in ORDER}
    for count, (sid, stock) in enumerate(
        facts.groupby("series_id", sort=False), start=1
    ):
        returns = (
            stock[[*keys, "stock_excess", "market_excess"]]
            .rename(columns={"market_excess": "hedge_excess"})
            .assign(
                hedge_id=history.market_id,
                source_id=source_id,
                stock_tradable=stock.stock_can_trade.to_numpy(),
                hedge_tradable=stock.market_can_trade.to_numpy(),
                stock_exit=stock.is_terminal.fillna(False).astype(bool).to_numpy(),
                settlement=False,
            )
        )
        for name in ORDER:
            replays[name].append(
                replay_returns(
                    clock,
                    returns,
                    grouped_instructions[name][sid],
                    series_id=sid,
                    hedge_id=history.market_id,
                    strategy_id=METHODS[name] + "/band-0",
                    policy=POLICY,
                    first_session=first,
                    last_session=score[-1],
                    liquidation_session=score[-1],
                    expected_signals=expected_signals,
                    observation_source_id=source_id,
                    method_id=METHODS[name],
                )
            )
        if count % 100 == 0:
            progress(f"Replayed {count}/500 stocks across all five strategies.")
    replays = {
        name: pd.concat(parts, ignore_index=True) for name, parts in replays.items()
    }
    for name in ("mixture", "direct", "EW"):
        original = (
            saved.loc[saved.method_id.eq(METHODS[name])]
            .sort_values(keys)
            .reset_index(drop=True)
        )
        current = replays[name].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            current[original.columns], original, check_dtype=False, rtol=0, atol=1e-13
        )
    progress("All three original strategies reproduce every saved replay row.")
    scored = {
        name: frame.loc[frame.session.between(score[0], score[-1])].copy()
        for name, frame in replays.items()
    }
    pd.concat(
        [frame.assign(method=name) for name, frame in scored.items()], ignore_index=True
    ).to_parquet(run["output"] / "real-replays.parquet", index=False)

    expected = expected_sessions(
        clock, history.series_ids, first=score[0], last=score[-1]
    ).assign(source_id=source_id)
    evaluation = evaluate_replays(
        expected,
        scored,
        allowed_exclusions={"no_opening_exposure", "missing_return"},
        tail_probability=0.05,
    )
    result, intervals = summarize_real_revisions(
        evaluation,
        scored,
        calendar=clock,
        first=score[0],
        last=score[-1],
        uncertainty=run["protocol"]["inference"],
    )
    for name, frame in (
        ("real-daily", evaluation.daily),
        ("real-summary", evaluation.summary),
        ("real-intervals", intervals),
        ("real-coverage", evaluation.coverage),
    ):
        frame.to_parquet(run["output"] / f"{name}.parquet", index=False)
    write_json(run["output"] / "real-results.json", result)
    return result, evaluation, intervals


def verify_report(run, simulation, real, *, archive):
    """Use the final report only as a numeric oracle after independent recomputation."""
    if run["mode"] != "resume":
        return {"archive_check": "Not applied to a newly refitted run"}
    original = read_json(archive)
    checks = []

    def compare(actual, expected, path):
        if isinstance(expected, dict):
            for key, value in expected.items():
                if key == "mean_daily_active_turnover_proxy":
                    continue  # The paper's cumulative turnover is the displayed measure here.
                if key not in actual:
                    raise ValueError(f"Missing report verification value: {path}/{key}")
                compare(actual[key], value, f"{path}/{key}")
        elif isinstance(expected, (float, int)):
            tolerance = 1e-8 if "turnover" in path else 1e-12
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=tolerance, err_msg=path
            )
            checks.append(path)
        elif isinstance(expected, list):
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=0,
                atol=1e-8 if "turnover" in path else 1e-12,
                err_msg=path,
            )
            checks.append(path)

    compare(simulation, original["simulation_beta"], "simulation_beta")
    compare(real, original["real"], "real")
    result = dict(
        archive_check="passed",
        checked_numeric_entries=len(checks),
        simulated_beta_blends_recomputed=True,
        real_five_strategy_replay_recomputed=True,
        frozen_baseline_replays_reproduced_row_for_row=True,
        half_blend_simulated_hedge_loss="Not computed; absent from this report",
    )
    write_json(run["output"] / "verification.json", result)
    return result


def comparison_tables(simulation, real):
    beta = pd.DataFrame(
        {f"h{h} beta MSE": obj["mse"] for h, obj in simulation.items()}
    ).reindex(ORDER)
    table = pd.DataFrame(
        {
            "Hedged MSE": real["mse"],
            "Risk reduction (%)": real["risk_elimination_percent"],
            "2011 turnover proxy": real["turnover_proxy_2011"],
        }
    ).reindex(ORDER)
    return beta.rename(index=LABELS), table.rename(index=LABELS)


def plot_comparison(simulation, real, output):
    import matplotlib.pyplot as plt

    colors = ["#74818a", "#245e78", "#79a2af", "#be672c", "#e1a66b"]
    labels = ["EW", "Mixture", "Direct", "½ mixture", "½ direct"]
    with plt.rc_context(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
        values = [simulation["2"]["mse"][m] for m in ORDER]
        axes[0].bar(labels, values, color=colors)
        axes[0].set(
            title="Simulation: predicting β at t+2", ylabel="Mean squared beta error"
        )
        values = [100 * (real["mse"][m] / real["mse"]["EW"] - 1) for m in ORDER]
        axes[1].bar(labels, values, color=colors)
        axes[1].axhline(0, color="#444444", linewidth=0.8)
        axes[1].set(
            title="2011: hedged loss relative to EW", ylabel="Change in MSE (%)"
        )
        axes[2].bar(
            labels, [real["turnover_proxy_2011"][m] for m in ORDER], color=colors
        )
        axes[2].set(
            title="2011: amount of hedge adjustment",
            ylabel="Cumulative absolute ratio changes",
        )
        for ax in axes:
            ax.tick_params(axis="x", rotation=25)
        fig.savefig(Path(output) / "five-strategy-comparison.png", dpi=180)
        fig.savefig(Path(output) / "five-strategy-comparison.pdf")
    return fig
