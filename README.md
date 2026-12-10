# When Should Extreme Observations Change a Hedge?

This project studies when an extreme stock return should change a stock–SPY
hedge, and the losses from reacting too much or too little.

## Layout and current implementation

```text
src/finance_data_access/   Reusable provider configuration, connections and requests
src/hedging/               Hedge research modules, sample plans and project paths
  domain/                  Market clock, observable histories and mechanism identities
  real_data/               Study-specific acquisition, cohort checks and CIZ preparation
  reference/, features/    Reference deliveries, observable schemas and selected methods
  simulation/              Shared path deliveries, Gaussian baseline and its calibration
  models/                  Independent fitted methods and sourced, unclipped forecasts
  strategy/                Decisions, execution, accounts and clocked replay
  evaluation/              Coverage, paired outcomes and statistical inference
tests/                     Contract, integration and provider tests
scripts/                   Shared development checks and offline acquisition audits
docs/                      Research design, architecture and usage guides
notebooks/                 Jupyter research sources (.ipynb)
data/                      Local inputs and prepared data (ignored)
reports/                   Local rendered output (ignored)
```

The data infrastructure loads the saved cohort and prepares point-in-time
stock and market observations on a common trading calendar. It separates
estimation inputs from trading and return-valuation facts. The
[observation interfaces](docs/observations.md) cover real and synthetic inputs,
bounded extraction and formation coverage.

Use `hedging.real_data` for the saved-study and in-memory CIZ entry points.
Use `hedging.simulation.methods.gaussian` for baseline generation and
`hedging.simulation.methods.gaussian.calibration` for its development calibration.
Other DGPs can deliver `hedging.simulation.SimulationOutput` to the same
feature and supervision pipeline. The [architecture](docs/architecture.md#dependency-boundaries)
identifies the owner and supported import path for each shared contract.

The [reference and simulation guide](docs/reference-simulation.md) runs a
synthetic example through causal EW estimation and features, development-only
simulator calibration, N/O/V/B path generation and family-grouped supervision
at two and three sessions. The [model handoff](docs/model-handoff.md#compose-reusable-model-components)
runs the candidate classifier, conditional and direct beta regressions, probability
calibration and prediction combination on synthetic inputs.

The [synthetic research notebook](notebooks/synthetic-replay.ipynb) runs both
experiments end to end. It fits on artificial families, compares forecast
errors, scores common-start revisions, and replays separate share-and-cash
accounts. A Gaussian naive Bayes replacement and an explicitly declared causal
feature use the same downstream interfaces. The notebook also illustrates paired
risk, costs and a synchronized date-block interval. Follow the [execution and evaluation guide](docs/execution-replay.md)
to start from existing forecasts, return series or execution records.
The [acquisition audit](docs/acquisition-audit.md#inputs-for-calibration-and-account-replay)
records the evidence needed for formal real-data calibration and execution.

The [working research design](docs/research-design.md) specifies the formal
study. Engineering examples and candidate settings are exercised on synthetic data.

Use that document for the sample, model inputs and outputs, execution timing,
validation choices and final evaluation. Keep personal submissions and private
working materials out of shared version control.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the team workflow and
[AGENTS.md](AGENTS.md) for coding-agent instructions.

## Installation

Use uv project management with `pyproject.toml` and `uv.lock`. The TOML declares
the complete research environment's direct dependencies, including tools kept
for future work; the lockfile records exact direct and transitive versions.
The full environment is included by default, without extras or dependency-group
flags. Keep both files under version control.

The shared default interpreter is Python 3.12.14, recorded in `.python-version`;
`pyproject.toml` permits Python 3.12.x. The version file selects a Python version,
not an environment directory. Choose the environment location before running
project commands from the repository root.

uv defaults to `.venv` inside the checkout. To reuse an existing environment
elsewhere, set `UV_PROJECT_ENVIRONMENT` in your terminal, replacing this example
with that environment's absolute directory:

```bash
export UV_PROJECT_ENVIRONMENT=/absolute/path/to/existing/.venv
test -x "$UV_PROJECT_ENVIRONMENT/bin/python"
```

Keep this setting local; do not put a personal path in shared configuration.
It applies to the current terminal session and must be set again in a new one
before using `uv add`, `uv remove`, `uv sync`, or `uv run`.
Activating an environment alone does not select it for uv project operations.
Confirm that the directory exists when reusing it: uv can create an environment
at a missing target path. See uv's [environment-path documentation](https://docs.astral.sh/uv/concepts/projects/config/#project-environment-path).

Check the lockfile and preview synchronization before changing the environment:

```bash
uv lock --check
uv sync --locked --dry-run
```

Review the selected Python, environment path, and package changes. `uv sync`
removes packages outside the default dependency set, so unexpected removals or
version changes need investigation before proceeding. After accepting the plan:

```bash
uv sync --locked
uv run --locked python -c "import sys; print(sys.executable); print(sys.version)"
uv run --locked --no-sync python scripts/check.py
```

`--locked` rejects a missing or stale lockfile instead of updating it implicitly.
`uv run` can synchronize the environment before launching a command; complete
the preview and approval step before using it during a migration. The project
is installed in editable mode, so `finance_data_access` and `hedging` remain importable
from `src/` without notebook path edits.

For an intentional dependency change, use `uv add PACKAGE` or `uv remove PACKAGE`.
These commands normally update the TOML, lockfile, and environment. To review
the installation plan first, use one of the following forms with a real package
name, then repeat the lock check, dry-run, synchronization, and tests above:

```bash
uv add --no-sync PACKAGE
uv remove --no-sync PACKAGE
```

The two commands illustrate separate operations. `--no-sync` updates dependency
records without installing or uninstalling packages. Removing a declaration can
also remove transitive dependencies; lack of a current code import is not by
itself a reason to remove a research tool. Review the TOML and lockfile together
when dependencies change. Do not use ad hoc `uv pip install` commands to maintain
the managed environment.

`pyproject.toml` and `uv.lock` are the maintained dependency records.
Other platforms may select different platform-specific entries from
the same lockfile; Windows and macOS have not been tested end to end.

Select the environment's interpreter as the notebook kernel. Launching
`uv run --locked jupyter lab` uses the selected project environment; check
`sys.executable` inside the notebook to confirm its kernel. Quarto is installed
separately and is not managed by the Python lockfile. Dependency checks and tests
do not establish the validity of research results.

## Local quality checks

After the initial synchronization, run the shared check entry point from the
repository root with the project environment selected:

```bash
uv run --locked --no-sync python scripts/check.py
```

Use this same command for delivery and CI. During development, run Ruff,
targeted Pyright checks and the tests relevant to the current change. Git and uv
must be available on `PATH`; the default `dev` group installs the check tools.
Pyright includes a locked Node runtime so checks do not download one at runtime.
`--no-sync` prevents the launch command from changing the environment before it
is checked. The script uses the running Python interpreter and checks that
environment, without creating another virtual environment or fixing files.
If synchronization is needed, review `uv sync --locked --dry-run` and synchronize
explicitly before running checks again.

The entry point runs these checks and reports each result:

- **Ruff lint:** basic import and Python errors using `E4`, `E7`, `E9`, and `F`.
- **Ruff format check:** consistency with the configured Python formatting.
- **Import contracts:** Import Linter checks the dependency boundaries declared
  in `pyproject.toml`, including indirect dependencies and independent model/DGP
  implementations. Architecture tests retain public-symbol, exact-cycle and
  isolated import checks that the declarative contracts do not cover.
- **Public interface types:** Pyright `basic` checks observation and simulation
  contracts, model inputs/outputs and strategy interfaces. The configuration
  excludes numerical fitting/training internals and Ledger's heterogeneous
  records from this initial scope. Unstubbed third-party implementation code
  is not used to infer types; DataFrame fields, units and time semantics remain
  runtime contracts. Notebooks are not checked. For a targeted check, use
  `uv run --locked --no-sync pyright path/to/changed_module.py`.
- **pytest:** local behavioral tests, supporting existing `unittest.TestCase`
  tests and ordinary pytest test functions. Provider tests use fake or mocked
  clients rather than live data requests.
- **Coverage:** line and branch coverage of selected Python source under `src/`,
  including Python subprocesses started by tests. The terminal report lists
  uncovered lines and branch destinations. A machine-readable report with
  separate line and branch totals is written to `reports/coverage/coverage.json`.
  No minimum coverage threshold is enforced.
- **Dependency consistency:** `uv lock --check` verifies TOML/lock agreement,
  `uv sync --locked --check` verifies the installed environment against the lock,
  and `uv pip check` checks installed dependency compatibility.

The default scope uses Git-tracked Python files and the check script itself.
For a pending milestone, append `--include` and the exact new Python paths,
including shared notebook helpers. For example, `--include src/hedging/reference/api.py
tests/test_reference.py` adds both files to the selected scope. For an
unstaged file move, supply `--move OLD NEW` for each pair. The check requires
an absent tracked source or test and its existing replacement, and prints
the paths it selects. After staging, Git supplies the new paths automatically.
Tests come from selected `tests/**/test*.py`
files, including files directly under `tests/`. The selected tests are
passed explicitly to pytest; an empty list fails before pytest starts, and
collecting no tests also fails. A missing tool or any failed check produces a nonzero
exit code, and a failed check does not prevent the remaining checks from running.
Missing prerequisites for selecting files cause an immediate failure.

Coverage uses the same selected files under `src/`. Tests, scripts,
dependencies and unselected research modules are outside the coverage scope;
selected source files that no test executes still appear with zero coverage.
An empty selected source list also fails. The entry point combines the settings
in `pyproject.toml` with this source list in a temporary coverage configuration,
uses fresh temporary measurement data, and removes both after the checks.
The JSON report is regenerated on each successful reporting step and is ignored
by Git under `reports/`. After a failed reporting step, any existing JSON report
may be from an earlier run. Always check the command's exit status. Local and
CI runs must use the shared entry point to retain this scope.

These checks establish local software behavior and environment consistency;
they do not validate research assumptions or empirical results. Format changes
and lint fixes remain explicit development actions rather than check side effects.

### Lightweight pre-commit hook

After selecting and installing the project environment as described above,
enable the shared native hook once per clone:

```bash
git config --local core.hooksPath .githooks
```

Keep `uv` on `PATH` and select the intended environment with
`UV_PROJECT_ENVIRONMENT` when using a shared environment. The hook uses
`uv run --offline --no-python-downloads --locked --no-sync`; it requires an
existing environment and never installs dependencies or fixes files.
It checks staged Python blobs with Ruff lint and format check, using the staged
`pyproject.toml`, and runs `git diff --cached --check`. Unstaged edits are not
substituted for the contents being committed. Known credential paths, private
data/output directories and notebook outputs/attachments are rejected.

The hook does not run pytest or execute notebooks. Delivery and remote CI
continue to use the full shared checks. Git does not activate hooks when cloning;
the command above is an explicit local choice.

## Continuous integration

[The CI workflow](.github/workflows/ci.yml) runs on pushes and pull requests
targeting `main`. Its `Quality checks` job uses a fresh GitHub-hosted
Ubuntu 24.04 runner, uv 0.13.1, and the Python version in `.python-version`.
It creates the runner's `.venv` with `uv sync --locked`, then executes the same
`uv run --locked --no-sync python scripts/check.py` command used locally.
Pull request runs use checkout's default merge reference to check the proposed
integration. Only committed files reach the runner; private data, credentials,
and untracked research files are not required.

The workflow pins the official checkout, Astral setup-uv, and upload-artifact
Actions to release commit SHAs. It grants only `contents: read`, disables
checkout credential persistence, and limits the job to 20 minutes. New runs
cancel older runs for the same event and branch or pull request; push and pull
request runs have separate concurrency groups. Dependency downloads are cached
through setup-uv using `uv.lock`, `pyproject.toml`, and `.python-version`; the
virtual environment is recreated and synchronized on every run.

All checks remain mandatory, with no coverage threshold. Bash's `pipefail`
keeps a failing check command's exit status while `tee` saves its output.
GitHub's Actions tab retains step logs under the repository's retention policy.
After the check step, successful and failed runs upload the check log and any
generated coverage JSON as the `quality-reports` artifact, retained for 14 days.
Runs that stop before checking have only the available GitHub step logs;
cancelled runs may not upload artifacts.

Open the workflow run's `Quality checks` job to inspect each step and
download `quality-reports` from the run summary. Workflow success does not itself
make CI a required merge check; branch protection and rulesets are configured
separately.

## Data and credentials

Use `hedging.paths.project_root()` and `hedging.paths.data_root()` to locate
the checkout and data. An absolute `HEDGE_DATA_DIR` process variable can select
an external data directory. These helpers do not create directories or download
anything.

`.env.example` lists settings without credentials. Load process settings with
`Settings.from_env()`, or pass an explicit private file to
`Settings.from_env(env_file=...)`. No credential file is discovered implicitly.
See [data access](docs/data-access.md) for examples and provider limitations.

Keep raw inputs and prepared tables separately under `data/` or the configured
external directory. Data and credentials are excluded from the public
repository. A clone needs its own authorized inputs and access configuration.

## Research notebooks

For the whitepaper, start with
[whitepaper-fullstack.ipynb](notebooks/whitepaper-fullstack.ipynb). It presents
the complete fixed-simulator workflow and recomputes the five-strategy report
comparison from frozen predictions. The [notebook guide](notebooks/README.md)
maps every source to its purpose and explains the resume/refit inputs.

Open `notebooks/synthetic-replay.ipynb` in Jupyter with the selected project
kernel, then restart the kernel and run all cells. It uses synthetic inputs
only and demonstrates model substitution, common-start revisions, independent
accounts and paired evaluation. The integration test also executes its code
cells without requiring Quarto.

`notebooks/cohort-coverage.ipynb` uses the authorized local `cohort_2005_ciz`
extract. It checks saved membership against formation records and coverage
through 2025. When `selected_stocks_2005.csv` is present, it also checks that
independently recorded membership. The fixed stock list is
`cohort_2005_ciz/cohort.parquet` under the configured data directory.

Use these consolidated research entry points:

| Notebook | Purpose |
| --- | --- |
| [whitepaper-fullstack.ipynb](notebooks/whitepaper-fullstack.ipynb) | Main whitepaper entry: data roles, fixed simulation, nine features, HGB and ridge fitting records, calibrated probabilities, five forecasts, beta accuracy and the 2011 hedge replay. |
| [research-main.ipynb](notebooks/research-main.ipynb) | Current fixed versus empirical-body/fixed-tail hybrid: matched generation, separate refitting with frozen home calibrations, cross-environment comparison and full-cohort 2011 development replay. Requires explicitly configured inputs and a new output directory. |
| [research-pooling.ipynb](notebooks/research-pooling.ipynb) | Beta-stage pooling diagnostic: use related-stock information to compare shared and stock-specific beta changes on synchronized development histories. |
| [empirical-baseline.ipynb](notebooks/empirical-baseline.ipynb) | Legacy Gaussian baseline: development calibration, simulated fitting/evaluation, and chronological hedge replay. |
| [research-robustness.ipynb](notebooks/research-robustness.ipynb) | Recent-support sensitivity, downstream impacts, mechanism ablation, and market-distribution mismatch. |

The optional [empirical-body generator](src/hedging/simulation/methods/hybrid/empirical_body.py)
and [joint FHS background](src/hedging/simulation/methods/hybrid/joint_fhs.py)
are explicitly selected hybrid variants. The empirical-body method has a standalone
native-treatment entry and an explicit published-treatment entry for paired
comparisons. Native treatments have a separate version; the current notebook
retains its recorded paired convention. FHS remains a background component.
The [diffusion method](src/hedging/simulation/methods/diffusion) contains the
conditional DDPM, pilot/search training conventions, checkpoint loading and an
independent family generator. Reusable algorithms do not require archived scripts
or private machine paths at import time.
The empirical-body configuration has not established a downstream improvement;
the joint FHS configuration did not pass its background screen. Neither is a
replacement default. Notebook helpers retain input loading, experiment selection,
calls to model fitting and evaluation, and report writing. Saved runs under ignored `reports/`
retain their original source snapshots and settings.

Additional classifier candidates are [RBF](src/hedging/models/methods/state/rbf.py),
[MLP](src/hedging/models/methods/state/mlp.py), and
[random forest](src/hedging/models/methods/state/random_forest.py). They share the
existing `fit_classifier` caller and named N/O/V/B probability contract.
[Alignment/energy candidates](src/hedging/features/methods/market_residual_features.py)
and [observable GLR](src/hedging/features/methods/glr.py) supplement the already
landed compact-nine configuration; they do not change its default predictors.
Dense synthetic reference/features use the existing EW/causal owners.
Alarm, probability and background diagnostics now live in `hedging.evaluation`.

The optional `features.methods.peer_pooling` method selects stable positively
correlated peers from bounded training residuals and pools observable evidence
with fixed weights. Missing peers remain unavailable. The pooling notebook uses
explicit `HEDGING_POOL_INPUTS`, `HEDGING_POOL_INPUT_MANIFEST`, `HEDGING_POOL_STUDY`
and fresh `HEDGING_POOL_OUTPUT` paths. Its current beta-pooling diagnostic also
requires `HEDGING_POOL_PREVIOUS`, the prior frozen-group screen directory.
`features.methods.peer_beta` estimates trailing beta changes with partial pooling.
The two HGB fits share compact9 plus own beta change/working SE; only the candidate
receives pooled estimates and peer disagreement. Fit on2010H1, calibrate background
exceedances on2010H2, and compare on2011. Binary labels denote an extra focal
intervention, not historical N/O/V/B states. Endpoint beta response errors use each
untouched counterpart, not unknown historical true beta. Neither diagnostic is a
hedge-performance result. Its paired date-block intervals condition
on frozen thresholds and groups; the historical background has unknown mechanisms.

The baseline and robustness notebooks default to no selected section. Choose one
section in the first configuration cell, restart the kernel, and run all cells;
restart again before switching sections. This selector prevents accidental
cross-section state reuse; it is not a holdout-access sandbox. Each section
retains its original settings and output directory under `reports/reruns/`.

Run baseline `calibration`, `simulation`, and `sequential` in that order when
those stages are authorized. In robustness, run `support` before `simulation`;
`impact` additionally needs baseline sequential outputs, and `ablation` needs
the baseline simulation and fitted sensitivity. `mismatch` needs only baseline
calibration. Main EW and fast/slow beta readiness remain cumulative; the
recent-support rule is a sensitivity experiment.

These historical sections are not a development-only substitute for the
current main experiment: calibration fingerprints complete saved input files,
and chronological replay reads 2015–2019 validation. Keep 2020–2025 final
outcomes sealed until method freeze, and authorize data access separately from
notebook selection. Consolidating sources does not rerun or revalidate results.

New notebook provenance hashes executable code and the provenance helper while
ignoring the section selector value, output, and presentation-only changes.
All other code remains fingerprinted, including other sections. Existing
byte-based hashes intentionally do not match: retain archived results and
reproduce them with their recorded revision, or generate matching upstream
artifacts for the consolidated source. Never overwrite provenance to force
reuse of incompatible artifacts.

Each research report has one executable notebook. The empirical notebooks also
use the shared `empirical_accounts.py`, `simulation_population.py`, and
`notebook_provenance.py` helpers in the same directory. Save shared notebooks
without licensed records in their outputs. Quarto is an optional, separately installed renderer
that consumes the same `.ipynb` files; no parallel source or conversion step is
needed. For example, after executing and inspecting a notebook:

```bash
quarto render notebooks/synthetic-replay.ipynb --to html --output-dir ../reports
```

HTML, PDF or Word exports belong in ignored `reports/`. Quarto does not execute
notebooks by default; request `--execute` only when intending to rerun the cells
and select the project interpreter with `QUARTO_PYTHON` if needed. See
[Quarto's notebook workflow](https://quarto.org/docs/computations/python.html#workflow).
Keep individual submissions and private working files outside the checkout
or in a local exclude list.
