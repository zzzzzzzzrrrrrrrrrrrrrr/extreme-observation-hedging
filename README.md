# When Should Extreme Observations Change a Hedge?

This project studies when an extreme stock return should change a stock–SPY
hedge, and the losses from reacting too much or too little.

## Layout and current implementation

```text
src/finance_data_access/   Reusable provider configuration, connections and requests
src/hedging/               Observations, mechanisms, reference estimates and supervision
  real_data/               Study-specific acquisition, cohort checks and CIZ preparation
  simulation/              Shared path deliveries, Gaussian baseline and its calibration
  models/                  Model inputs, fitted baselines and unclipped prediction outputs
tests/                     Contract, integration and provider tests
scripts/                   Shared development checks and offline acquisition audits
docs/                      Research design, architecture and usage guides
notebooks/                 Executable research sources
data/                      Local inputs and prepared data (ignored)
reports/                   Local rendered output (ignored)
```

The data infrastructure loads the saved cohort and prepares point-in-time
stock and market observations on a common trading calendar. It separates
estimation inputs from trading and return-valuation facts. The
[observation interfaces](docs/observations.md) cover real and synthetic inputs,
bounded extraction and formation coverage.

Use `hedging.real_data` for the saved-study and in-memory CIZ entry points.
Use `hedging.simulation.gaussian` for baseline generation and
`hedging.simulation.calibration` for its development calibration.
Other DGPs can deliver `hedging.simulation.SimulationOutput` to the same
feature and supervision pipeline. The [architecture](docs/architecture.md#software-dependencies)
identifies the owner and supported import path for each shared contract.

The [reference and simulation guide](docs/reference-simulation.md) runs a
synthetic example through causal EW estimation and features, development-only
simulator calibration, N/O/V/B path generation and family-grouped supervision
at two and three sessions. The [model handoff](docs/model-handoff.md#run-the-m3-baseline)
runs the candidate classifier, conditional and direct beta regressions, probability
calibration and prediction combination on synthetic inputs. Decision functions
turn forecasts into dated instructions or common-start targets. Formal real-data
calibration and share-level replay have separate data and research requirements.
The [acquisition audit](docs/acquisition-audit.md) records the fixed-cohort query,
per-year coverage, terminal evidence, outstanding inputs and reproduction commands.

The [working research design](docs/research-design.md) specifies the full study:
calibrate simulations from real development data, train shared state-probability
and conditional-beta-mean models, and apply their predictions to hedge decisions
on real histories. It separates hedge targets from actual trading and evaluates
risk, turnover and costs on held-out data. This simulation-trained pipeline is a
design to implement and validate, not an existing end-to-end result.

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

`requirements.txt` retains the original package pins as a historical migration
baseline. It is not an installation source and must not be updated alongside
dependency changes; `pyproject.toml` and `uv.lock` are the maintained dependency
records. Other platforms may select different platform-specific entries from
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

Use this same command for local development and CI. Git and uv must be
available on `PATH`; Ruff, pytest, and pytest-cov are installed by the default
`dev` group.
`--no-sync` prevents the launch command from changing the environment before it
is checked. The script uses the running Python interpreter and checks that
environment, without creating another virtual environment or fixing files.
If synchronization is needed, review `uv sync --locked --dry-run` and synchronize
explicitly before running checks again.

The entry point runs these checks and reports each result:

- **Ruff lint:** basic import and Python errors using `E4`, `E7`, `E9`, and `F`.
- **Ruff format check:** consistency with the configured Python formatting.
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
For a pending milestone, append `--include` and the exact new source and test
paths to the same command. For example, `--include src/hedging/reference.py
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

## Research reports

From the checkout root, with the project environment selected as described under
Installation and the local `cohort_2005_ciz` extract present, audit the saved
membership against the formation snapshot and history, then check follow-up
coverage through 2025.

```bash
uv run --locked quarto render notebooks/cohort-coverage.qmd --output-dir ../reports --execute-daemon 0
```

The coverage report reads the formation snapshot, history, study returns and
both saved cohort copies. When the companion `selected_stocks_2005.csv` is
present, it also checks the exact membership against that list. Open
`reports/cohort-coverage.html` for the aggregate tables. The formation-date stock list is in `cohort_2005_ciz/cohort.parquet`
under the data directory.

Keep shared analysis sources in `notebooks/` and generate reports from those
sources with Quarto, installed separately. Set `QUARTO_PYTHON` if needed to
select the same interpreter as the notebook kernel. Choose fonts available on
the rendering machine. See [Quarto's notebook workflow](https://quarto.org/docs/computations/python.html#workflow).

Rendered outputs in `reports/` are ignored by Git. Keep individual submissions
and private working files outside the checkout or in a local exclude list;
shared ignore rules describe file categories used by the team.
