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

The shared default interpreter version is Python 3.12.14, recorded in
`.python-version`. Select and activate the intended environment; its location
is a contributor's choice. Confirm its executable and version before installing.
From the repository root:

```bash
python -c "import sys; print(sys.executable); print(sys.version)"
uv pip install --python python --editable '.[research,report]'
python -B -m unittest discover -s tests -v
```

These commands use uv's pip interface with an explicitly selected interpreter.
An absolute executable path can replace `python` after `--python`.
`pyproject.toml` permits Python 3.12.x; `.python-version` supplies the default
version request for tools that read it. The file does not select an environment
directory or override an explicitly chosen interpreter.
`uv run` and `uv sync` use a separate project-environment workflow and are not
substitutes for these commands.

`pyproject.toml` declares project dependencies and Python compatibility.
`requirements.txt` is an optional pinned snapshot of a validated Python 3.12.14
Linux environment, including additional workspace tools. To use that snapshot
instead, replace the installation command with:

```bash
uv pip install --python python -r requirements.txt
uv pip install --python python --no-deps --editable .
```

If the selected environment already contains the required dependencies, only
the second command is needed to register the checkout. Editable installation
makes `finance_data` and `hedging` importable without notebook path edits.
Select the same interpreter as the notebook kernel. Windows and macOS have not
been tested end to end.

To update an existing environment after pulling a revised snapshot, select the
same interpreter and preview the changes before installing:

```bash
uv pip install --python python -r requirements.txt --dry-run
uv pip install --python python -r requirements.txt
uv pip check --python python
python -B -m unittest discover -s tests -v
```

No environment deletion or new clone is needed. Git updates the files, not the
installed packages. Installation adds missing packages and aligns differing
versions with the pins; unrelated packages remain installed. Use `pip install`
rather than `pip sync` for a shared environment, since synchronization removes
packages absent from the snapshot. The snapshot includes CVXPY and its solvers
as optimization tools; the current provider adapters do not require them.
Version pins and these checks verify the present setup, not compatibility with
arbitrary future dependency or research-code changes.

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

From the checkout root, with the selected research environment active and the
local `cohort_2005_ciz` extract present, replay the formation draw and audit
follow-up coverage through 2025.

```bash
quarto render notebooks/cohort-coverage.qmd --output-dir ../reports --execute-daemon 0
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
