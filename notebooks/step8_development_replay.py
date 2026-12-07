"""Apply sealed Step 8 models to the bounded development tapes and paired families."""

from pathlib import Path

import pandas as pd

from step8_development_inputs import SLOW_SPEEDS, sha
from step8_hedge_evaluation import (
    apply_matched_slow,
    evaluate_real,
    evaluate_simulation,
)
from step8_model_experiment import deploy, load_suites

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


def predicted(frame, suites, sim=False):
    """Pass only named observable inputs to predictors, preserving missing forecasts."""
    observables = list(suites["primary"].common_columns)
    pred = deploy(suites, frame[observables])
    fields = [*MARKET_FIELDS, *(TRUTH_FIELDS if sim else ())]
    out = frame[fields].copy()
    vals = {
        f"{name}_h{h}": frame[field]
        for name, field in [*BENCHMARKS.items(), *((m, m) for m in SLOW)]
        for h in (2, 3)
    }
    learned = [f"{m}_h{h}" for m in LEARNED for h in (2, 3)]
    return pd.concat(
        [out, pred[learned], pd.DataFrame(vals, index=frame.index)], axis=1
    )


def save_tables(results, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for key, frame in results.items():
        frame.to_csv(folder / f"{key}.csv", index=False)


def economic_replay(inputs, models, output, energy_cut):
    inputs, output = Path(inputs), Path(output)
    suites = load_suites(models)
    real_inputs = pd.read_csv(inputs / "real-inputs.csv").set_index("file")
    pieces = []
    for file, row in real_inputs.iterrows():
        p = inputs / "real" / file
        if sha(p) != row.sha256:
            raise ValueError(f"Real development feature checkpoint changed: {file}")
        pieces.append(predicted(pd.read_parquet(p), suites))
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
        chunk = predicted(pd.concat(pieces, ignore_index=True), suites, sim=True)
        chunks.append(apply_matched_slow(chunk, real["real_slow_turnover"]))
    sim = evaluate_simulation(
        pd.concat(chunks, ignore_index=True),
        [*METHODS, "turnover_matched_ew"],
        energy_cut=energy_cut,
        draws=1999,
    )
    save_tables(sim, output)
    return output
