# Step 8 development runs

Use the locked project environment and the [team study extract](observations.md).
The empirical run requires the original formation cohort with its size strata,
the study manifest, the CRSP/SPY daily Parquet dataset and the dated RF table.
The same extract supplies Step 7 training in 2006–2009 and Step 8 observations
in 2006–2014. Declare the verified RF unit as `decimal` or `percent`.
The files under `reports/` are generated locally.

## Source layout

- `src/hedging/real_data/step8_study.py` reads and verifies the bounded study
  extract against the Step 7 calibration receipt.
- `src/hedging/features/methods/step8/` defines the causal predictors, and
  the Step 8 modules under `src/hedging/models/methods/` fit and apply the
  candidate models.
- `notebooks/` contains the three reports and their experiment runners.
  They deliver named `Forecasts` on the original observation clock and call
  the shared strategy interfaces for both revision targets and chronological
  return replay. The partial adjustment uses the last actually filled hedge
  available at each signal close. Ordinary and large-volatility simulation
  paths keep their declared simulator versions and market identities.

## Run from a clean checkout

Run the commands from the repository root after [environment setup](../README.md#installation).
Set the study path and its verified RF unit for your extract.

```sh
study=/path/to/cohort_2005_ciz/study
rf_unit=decimal
run=reports/step8-development

uv run --locked --no-sync python scripts/calibrate_fixed_market.py \
  --study "$study" --rf-unit "$rf_unit" --output "$run/step7"
uv run --locked --no-sync python notebooks/step8_run_record.py \
  --study "$study" --rf-unit "$rf_unit" --calibration "$run/step7" --output "$run/v1"
uv run --locked --no-sync python notebooks/step8_v2_experiment.py run \
  "$run/v1" "$run/v2" --study "$study" --calibration "$run/step7" --rf-unit "$rf_unit"
uv run --locked --no-sync python notebooks/step8_v3_experiment.py run \
  "$run/v1" "$run/v2" "$run/v3" "$run/step7"
```

- V1 builds the role-separated simulated families and real observable panel,
  fits and scores the forecast models, and evaluates the hedge policies.
- V2 uses the V1 training roles and calibrated classifier, fits the BSWA
  overlays, and scores a fresh innovation draw on the reserved anchors.
- V3 fixes the V2 predictions and calibrates directional filters on the
  separate calibration population. It scores the same families as V2.

Each stage records the input and output hashes used by its consumers. Keep the
bundle and stage directories together. Use a fresh run directory when the study
or code changes. Model checkpoints are Python pickles. Read only those produced
by your own run or verified in a trusted local bundle.

The V1 input receipt binds the real session calendar and its preceding close.
Simulated forecasts use the clocks and versions declared in the sample plan.
V2 receipts record which verified input shards produced each prediction
shard. V3 restores observable features from those exact files rather than
depending on a contributor's exported predictions or local cache.

## Render the reports

Open the notebooks in the project kernel from the `notebooks/` directory
and run them in order. The notebooks call the same Python entry points and
compute the displayed tables from the verified local outputs.

| Notebook | Local output variable |
| --- | --- |
| [V1 forecasts and hedge replay](../notebooks/step8-fixed-market-learning.ipynb) | `STEP8_V1_RUN` |
| [V2 BSWA overlays](../notebooks/step8-v2-bswa-overlay.ipynb) | `STEP8_V2_RUN` |
| [V3 directional filters](../notebooks/step8-v3-directional.ipynb) | `STEP8_V3_RUN` |

Pass absolute paths in the kernel environment. Set `STEP8_STUDY`,
`STEP8_RF_UNIT`, and `STEP8_CALIBRATION` to the original study, its verified RF
unit, and the Step 7 bundle. Use `STEP8_V1_RUN` and `STEP8_V2_RUN` for a downstream
report's parent directories when the run is outside the defaults. The CLI
example writes Step 7 to `reports/step8-development/step7`. Point
`STEP8_CALIBRATION` there when displaying those results.

## Check the code without market data

The simulator demo generates a synthetic family. The Step 8 tests use
constructed observations to check feature timing, training population
separation, directional rules and hedge accounting.

```sh
uv run --locked --no-sync python scripts/demo_fixed_market.py --seed 41
uv run --locked --no-sync python -m pytest -q tests/test_step8_*.py
```

Exact empirical replay requires the same study vintage, formation roster,
RF units, seed and locked environment. Results from these runs are development
evidence.
