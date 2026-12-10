# Notebook guide

Start with **[whitepaper-fullstack.ipynb](whitepaper-fullstack.ipynb)** for the
whitepaper's complete five-strategy comparison. The other notebooks serve
specific research or diagnostic purposes; they are not prerequisites for
reading or reproducing that comparison.

The verified report run completed all ten code cells; the five-strategy
comparisons match the paper. Generated HTML reports and executed notebooks
are saved under `reports/` on the research checkout. This repository contains
the source notebooks; generated results and private inputs are not distributed
in Git.

| Notebook | Purpose | Place in the current work |
| --- | --- | --- |
| `whitepaper-fullstack.ipynb` | Data roles, fixed simulation, nine features, fitted HGB and ridge models, probability calibration, five forecasts, beta accuracy and historical replay. Recomputes the final comparison from the frozen deliveries by default. | **Primary report entry.** |
| `research-main.ipynb` | Empirical-body hybrid versus fixed simulation, including downstream cross-environment comparisons. | Optional simulator experiment; not the whitepaper reproduction entry. |
| `research-pooling.ipynb` | Related-stock information at the beta-estimation stage, including shared versus stock-specific changes. | Optional pooling diagnostic. |
| `cohort-coverage.ipynb` | Fixed-cohort construction, composition, survival and coverage. | Data audit. Its broader follow-up is outside the report's 2011 replay; do not execute it as part of this reproduction. |
| `synthetic-replay.ipynb` | Gaussian synthetic example of model fitting and sequential replay. | Small pipeline demonstration and accounting check. |
| `empirical-baseline.ipynb` | Earlier calibration, simulation, training and replay configurations. | Historical experiment collection; consolidation is deferred. |
| `research-robustness.ipynb` | Earlier support sensitivity, mechanism ablation, downstream sensitivity and simulation mismatch experiments. | Historical experiment collection; consolidation is deferred. |
| `draft-report.ipynb` | Earlier draft assembly and report figures. | Protected user notebook; unchanged. |
| `empirical-research-brief.ipynb` | Preliminary empirical research summary. | Protected user notebook; unchanged. |
| `empirical-tail-diagnostics.ipynb` | Diagnostics of historical hedge effectiveness and tail behavior. | Protected user notebook; unchanged. |
| `extreme-return-followup.ipynb` | Extreme-return definitions, neighboring returns, reversal and support. | Protected user notebook; unchanged. |

Only the primary entry is needed for the current paper's results. Simulator
and pooling notebooks remain useful when those questions are revisited. The
historical collections and protected notebooks were not deleted or rewritten
in this consolidation.

## What the primary notebook does

The default resume mode verifies the saved fixed-simulator run, presents its
generation and fitting records, and uses its saved predictions to rebuild the
five strategies: EW, direct ridge, state mixture, half-shrunk direct ridge and
half-shrunk state mixture. It recomputes beta MSE and the historical replay,
including paired comparisons, and checks them against the paper's saved
results. It does not refit a model in resume mode.

The notebook also exposes an explicit refit mode that calls the existing
simulation, feature, fitting, calibration and replay functions with the paper's
settings. Inspect the configuration cell before changing modes. Resume needs
the frozen deliveries and the local study. Its calendar can be reconstructed
from bounded SPY dates and must match the saved calendar identity. Refit also
needs the verified simulator inputs and their lock record. The original
temporary input directory is currently absent, so fresh generation requires
restoring those inputs. Private inputs are not distributed in Git. Historical
reads for this report are bounded through 2011.

Open the source notebook with the existing project kernel and run its cells
in order. `MODE = "resume"` is the default. Configuration supports
`HEDGING_FULLSTACK_STUDY`, `HEDGING_FULLSTACK_INPUTS`,
`HEDGING_FULLSTACK_LOCK` (refit), and `HEDGING_WHITEPAPER_OUTPUT`.
Each run creates a new `reports/whitepaper-fullstack-<timestamp>/` directory
unless an explicit new output path is supplied.

Source notebooks stay here. Executed notebooks, tables, plots and provenance
belong under `reports/`; an `.executed.ipynb` there is a generated run record,
not another experiment entry. Python files alongside the notebooks organize
calls and format outputs. Reusable statistical algorithms remain under
`src/hedging/` in their existing module owners.
