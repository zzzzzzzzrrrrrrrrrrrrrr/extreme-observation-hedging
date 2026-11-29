# When Should Extreme Observations Change a Hedge?

This project studies when an extreme stock return should change a stock–SPY
hedge, and the losses from reacting too much or too little.

## Layout and current implementation

```text
src/finance_data/   Provider configuration, connections, and requests
src/hedging/        Research code, including cohort selection
tests/              Project tests
docs/               Data access and working research design
notebooks/          Executable research sources
data/               Local inputs and prepared data (ignored)
reports/            Local rendered output (ignored)
```

The current code covers provider access, return-panel preparation, fixed-cohort
selection and coverage checks, and an early exponentially weighted regression
baseline with return-based hedge comparisons. That baseline does not yet
implement the proposed shrinkage specification or a full share-level trading
ledger.

The [working research design](docs/research-design.md) specifies the next stage:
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
uv run --locked python -B -m unittest discover -s tests -v
```

`--locked` rejects a missing or stale lockfile instead of updating it implicitly.
`uv run` can synchronize the environment before launching a command; complete
the preview and approval step before using it during a migration. The project
is installed in editable mode, so `finance_data` and `hedging` remain importable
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
Installation and the local `cohort_2005_ciz` extract present, replay the formation
draw and audit follow-up coverage through 2025.

```bash
uv run --locked quarto render notebooks/cohort-coverage.qmd --output-dir ../reports --execute-daemon 0
```

The coverage report reads the formation snapshot, history, study returns and
both saved cohort copies. Open `reports/cohort-coverage.html` for the aggregate
tables. The formation-date stock list is in `cohort_2005_ciz/cohort.parquet`
under the data directory.

Keep shared analysis sources in `notebooks/` and generate reports from those
sources with Quarto, installed separately. Set `QUARTO_PYTHON` if needed to
select the same interpreter as the notebook kernel. Choose fonts available on
the rendering machine. See [Quarto's notebook workflow](https://quarto.org/docs/computations/python.html#workflow).

Rendered outputs in `reports/` are ignored by Git. Keep individual submissions
and private working files outside the checkout or in a local exclude list;
shared ignore rules describe file categories used by the team.
