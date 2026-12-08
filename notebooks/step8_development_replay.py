"""Apply sealed Step 8 models to the bounded development tapes and paired families."""

from pathlib import Path

import pandas as pd

from hedging.features.methods.step8 import FEATURE_SPEC_ID
from hedging.models import Signals
from hedging.simulation.methods.fixed_market.frozen import DGP_ID, DGP_VERSION
from step8_development_inputs import SLOW_SPEEDS, load_real_clock, sha
from step8_sample_delivery import FEATURES, load_sample_plan
from step8_hedge_evaluation import (
    apply_matched_slow,
    attach_public_decisions,
    reference_levels,
    evaluate_real,
    evaluate_simulation,
)
from step8_model_experiment import forecast_records, load_suites

LEARNED = (
    "primary_mixture",
    "primary_direct_ridge",
    "primary_direct_gbdt",
    "primary_direct_gbdt_budget",
    "sensitivity_mixture",
    "sensitivity_direct_ridge",
    "sensitivity_direct_gbdt",
    "sensitivity_direct_gbdt_budget",
    "primary_mixture_base",
    "primary_mixture_bo",
    "primary_mixture_bv",
)
BENCHMARKS = {
    "ew_reference": "beta_after",
    "rolling_ols": "rolling_ols_beta",
    "bswa": "bswa_beta",
    "robust_wls": "robust_wls_beta",
}
SLOW = tuple(f"ew_slow_{h}" for h in SLOW_SPEEDS)
METHODS = (*LEARNED, *BENCHMARKS)
MARKET_FIELDS = [
    "series_id",
    "session",
    "market_excess",
    "stock_excess",
    "stock_can_trade",
    "market_can_trade",
    "is_terminal",
    "paired_return_available",
    "beta_before",
    "market_energy_5",
    "size_quintile",
    "is_extreme",
]
TRUTH_FIELDS = [
    "stock_id",
    "family_id",
    "mechanism",
    "variant",
    "relative_day",
    "true_beta",
]


def signal_batches(frame, *, source_id=None, calendar=None, plan=None):
    """Bind observed rows to their actual clock and origin; truth stays outside Signals."""
    keys = ["series_id", "session"]
    columns = [*keys, *FEATURES]
    if plan is None:
        if source_id is None or calendar is None or "variant" in frame:
            raise ValueError(
                "Real replay requires its verified shard identity and calendar"
            )
        yield (
            frame,
            Signals(
                frame[columns],
                calendar,
                source_id,
                FEATURE_SPEC_ID,
                feature_columns=FEATURES,
            ),
        )
        return
    if source_id is not None or calendar is not None:
        raise ValueError("Simulated sources and clocks are owned by the sample plan")
    # A generation can own several ordinary siblings; stress variants have their own generations.
    declarations = frame[
        ["series_id", "family_id", "mechanism", "variant"]
    ].drop_duplicates()
    if declarations.series_id.duplicated().any():
        raise ValueError("A simulated path has conflicting owners or variants")
    paths = []
    for row in declarations.itertuples(index=False):
        path = plan.paths.get(row.series_id)
        if path is None or (path.family_id, path.mechanism) != (
            row.family_id,
            row.mechanism,
        ):
            raise ValueError(
                "Simulated path has no matching declaration in the sample plan"
            )
        transfer = None
        version = DGP_VERSION
        if row.variant in ("Vx1.5", "Vx2"):
            magnitude = {"Vx1.5": 1.5, "Vx2": 2.0}[row.variant]
            if path.mechanism != "V":
                raise ValueError(
                    "Only the V mechanism supports the declared SD stresses"
                )
            version = f"{DGP_VERSION}/V-sd-{magnitude.hex()}"
            transfer = version
        elif row.variant != "ordinary":
            raise ValueError("Unrecognized simulation stress")
        if (path.dgp_id, path.dgp_version) != (DGP_ID, version):
            raise ValueError(
                "DGP version differs from the registered ordinary or stressed law"
            )
        paths.append(
            (row.series_id, path.generation_id, path.clock_id, version, transfer)
        )
    sources = pd.DataFrame(
        paths, columns=["series_id", "generation", "clock", "version", "transfer"]
    )
    groups = sources.groupby(
        ["generation", "clock", "version", "transfer"], sort=False, dropna=False
    )
    for (generation, clock_id, version, transfer), members in groups:
        batch = frame.loc[frame.series_id.isin(members.series_id)]
        observation = batch[columns].copy()
        observation.attrs.update(
            generation_id=generation, dgp_id=DGP_ID, dgp_version=version
        )
        yield (
            batch,
            Signals(
                observation,
                plan.calendars[clock_id],
                generation,
                FEATURE_SPEC_ID,
                transfer_id=transfer if pd.notna(transfer) else None,
                feature_columns=FEATURES,
            ),
        )


def predict_batch(batch, signals, suites, *, simulation=False):
    """Give each economic method its native forecast before projecting decisions and realized returns."""
    forecasts = {}
    market_ids = batch.observed_market_id.unique()
    if len(market_ids) != 1 or pd.isna(market_ids[0]):
        raise ValueError("The forecast tape needs one observed market instrument")
    for name, suite in suites.items():
        for result in forecast_records(suite, signals, target_prior_id=name).values():
            forecasts[result.method_id] = result
    for group in ("base", "bo", "bv"):
        result = forecast_records(
            suites["primary"],
            signals,
            target_prior_id="primary",
            group=group,
            include_direct=False,
        )["mixture"]
        forecasts[result.method_id] = result
    for method, field in (*BENCHMARKS.items(), *((name, name) for name in SLOW)):
        # All revision-size comparisons use the study's common pre-update EW beta.
        forecasts[method] = reference_levels(
            batch,
            signals.calendar,
            signals.source_id,
            method,
            batch[field],
            reference_spec_id=f"{FEATURE_SPEC_ID}/{field}",
            hedge_id=market_ids[0],
        )
    return attach_public_decisions(
        batch[[*MARKET_FIELDS, *(TRUTH_FIELDS if simulation else ())]], forecasts
    )


def save_tables(results, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for key, frame in results.items():
        frame.to_csv(folder / f"{key}.csv", index=False)


def economic_replay(inputs, models, output, energy_cut):
    inputs, output = Path(inputs), Path(output)
    suites = load_suites(models)
    calendar = load_real_clock(inputs)
    plan = load_sample_plan(inputs)
    real_inputs = pd.read_csv(inputs / "real-inputs.csv").set_index("file")
    pieces = []
    for file, row in real_inputs.iterrows():
        p = inputs / "real" / file
        if sha(p) != row.sha256:
            raise ValueError(f"Real development feature checkpoint changed: {file}")
        for batch, signals in signal_batches(
            pd.read_parquet(p), source_id=f"study-step8:{row.sha256}", calendar=calendar
        ):
            pieces.append(predict_batch(batch, signals, suites))
    real_panel = pd.concat(pieces, ignore_index=True)
    del pieces
    real = evaluate_real(
        real_panel,
        METHODS,
        primary="primary_mixture",
        energy_cut=energy_cut,
        slow_methods=SLOW,
        fee_bps=(1, 5, 10),
        draws=1999,
        block_length=20,
    )
    del real_panel
    save_tables(real, output)
    jobs = pd.read_csv(inputs / "requested-families.csv")
    admission = pd.read_csv(inputs / "family-admissions.csv")
    files = jobs.loc[jobs.role.eq("test"), ["family"]].merge(
        admission.loc[admission.accepted], on="family", validate="one_to_one"
    )
    chunks = []
    for offset in range(0, len(files), 24):
        pieces = []
        for r in files.iloc[offset : offset + 24].itertuples():
            path = inputs / "test" / f"{r.family}.parquet"
            if sha(path) != r.sha256:
                raise ValueError(f"Independent test family changed: {r.family}")
            pieces.append(pd.read_parquet(path))
        for batch, signals in signal_batches(
            pd.concat(pieces, ignore_index=True), plan=plan
        ):
            chunk = predict_batch(batch, signals, suites, simulation=True)
            chunks.append(
                apply_matched_slow(chunk, real["real_slow_turnover"], plan=plan)
            )
    sim = evaluate_simulation(
        pd.concat(chunks, ignore_index=True),
        [*METHODS, "turnover_matched_ew"],
        energy_cut=energy_cut,
        draws=1999,
        plan=plan,
    )
    save_tables(sim, output)
    return output
