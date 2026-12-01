# Research Software Architecture

This is the code map and boundary contract for collaborative hedge research.
Shared infrastructure owns data meaning and accounting; researchers choose
algorithms, causal features and experiment parameters. Low coupling, cohesive
ownership and information hiding let those choices evolve independently.
The [research design](research-design.md) is authoritative for mathematics,
samples and statistical protocols. Commands belong in the [README](../README.md).

## Architecture Skeleton

```text
src/
  finance_data_access/     provider configuration, connections and requests
  hedging/
    domain/                observations, market clock and mechanism identities
    real_data/             CIZ adaptation, fixed cohort and study preparation
    reference.py           sequential reference estimates and causal features
    simulation/
      contracts.py         SimulationOutput delivery boundary
      calibration.py       development-only baseline DGP calibration
      gaussian.py          baseline generator and its parameters
    samples.py             path lives, frozen family splits and supervision
    models/
      contracts.py         observable inputs and prediction records
      training.py          verified training populations and weights
      classifier.py        candidate Model A
      experts.py           candidate Model B
      direct.py            candidate direct benchmark
      _fitting.py          private helpers shared by the baseline fitters
      probabilities.py     calibration and prior adjustment
      combination.py       probability-weighted beta levels
      reference.py         historical reference forecast adapter
    strategy/
      accounting.py        economic facts, policy and state snapshots
      decision.py          targets and dated instructions
      execution.py         orders and modeled fills
      ledger.py            sole owner of mutable shares and cash
      replay.py            chronological execution/accounting coordination
    evaluation/            coverage, losses, paired comparison and inference
    paths.py               explicit project input/output locations
notebooks/                 Jupyter experiment orchestration and interpretation
scripts/                   operational checks and data audit entry points
tests/                     contracts, independent examples and integration
```

Package roots selectively export common entry points. Symbols declared in a
public module's `__all__` may also be imported through that module's path; an
algorithm need not be re-exported at the package root. Underscored helpers,
private attributes and fitted estimator internals are not cross-owner APIs.
A model or DGP may occupy one file or a package with internal helpers. File
count does not define a subsystem boundary.

## Module Ownership

| Owner and public entry | Owns | Does not own |
| --- | --- | --- |
| `finance_data_access.DataAccess` and adapters | Explicit provider requests and client lifecycle | Cohort selection or research cleaning |
| `hedging.domain`: `TradingCalendar`, `ObservationHistory`, `PairSelection`, `prepare_observations`, `MECHANISMS` | Observation facts, information availability, clock and N/O/V/B names | Estimator readiness or trading decisions |
| `hedging.real_data`: `prepare_ciz_observations`, `load_study_observations`; public cohort modules | Provider flag interpretation, identity checks, session preparation and fixed-cohort verification | Reference estimation or simulation |
| `hedging.reference` | Before estimate, current prediction residual, after estimate and causal features | Truth, model fitting or execution |
| `hedging.simulation.SimulationOutput`; concrete DGP modules | Separated observations/truth, source and requested path lives; each DGP owns its law/calibration | Feature definitions or model selection |
| `hedging.samples` | Frozen family roles, expected sample schedule, target alignment and delivery completeness | Fitting, model transforms or real inference |
| `hedging.models`: `Experiment`, `Signals`, `ReferenceInputs`, `Probabilities`, `ExpertLevels`, `Forecasts`; public fit/calibration functions | Prediction contracts and algorithm-specific parameters/transforms; independent A, B and direct fits | Portfolio constraints or account state |
| `hedging.strategy`: `revision_targets`, `hedge_instructions`, `replay_shares`, `replay_returns`; public accounting/execution/ledger modules | Targets, execution and accounting, each with a distinct owner | Re-estimating forecasts or selecting experiment settings |
| `hedging.evaluation` | Independent expected keys, coverage, losses, paired summaries and uncertainty | Selecting samples from performance or running models |
| Notebook | Explicit configuration, calls, artifact retention, comparisons and plots | Duplicated shared accounting or statistical algorithms |

Reusable computations belong in `src` when they need independent tests or
repeated use. There is no obligatory experiments package. Notebooks may start
from verified intermediate artifacts rather than regenerate their inputs.

## Logical Data Flow

Arrows below carry records, not Python imports.

```mermaid
flowchart LR
    R[Real observations] --> E[Reference and causal features]
    E --> C[Development-only DGP calibration]
    C --> S[SimulationOutput]
    S --> O[Observable histories]
    O --> E
    S --> T[Separate truth and path manifest]
    E --> J[Aligned samples and frozen family roles]
    T --> J
    J --> M[Independent fits and probability calibration]
    E --> P[Observable inference]
    M --> P
    P --> F[Unclipped Forecasts]
    F --> D[Revision targets or dated instructions]
    D --> X[Scoring or chronological replay]
    K[Realized returns / execution facts] --> X
    X --> V[Coverage, paired evaluation and inference]
    Q[Independent expected keys] --> V
```

Real inference needs observable inputs and fitted artifacts, never truth or
sample construction. Historical reference forecasts carry their reference
specification without inventing a training population.

## Public API and Contracts

Records use explicit DataFrames and small data classes. Keys, provenance and
availability are part of the contract, not candidate predictors. Detailed
fields and calls live in the [observation guide](observations.md),
[reference/simulation guide](reference-simulation.md),
[model handoff](model-handoff.md) and [replay guide](execution-replay.md).

| Boundary | Required meaning |
| --- | --- |
| Observation | Unique series/session on a declared market clock, actual market identity, decimal simple/excess returns, RF and information availability. Missing rows, unavailable returns, terminal facts and selection rules are distinct. Caller supplies data and explicit access bounds. |
| Reference | Before estimate uses earlier available observations; the current residual is computed once; after estimate reports whether the pair updated it. Readiness is separate from selection. |
| Features / `Signals` | Explicit ordered feature columns bound to a feature specification, keyed by series and signal session. The supplied default set is a candidate, not a permanent vocabulary. Numeric/boolean values permit explicit missingness; truth, family/split identity and provenance cannot be predictors. |
| Simulation / samples | Observations and truth are separate. Source, DGP/version, clock and feature specification agree. Requested path lives and sample windows are independent of delivered rows. Frozen family roles prevent batch contamination; availability is target-specific. |
| Prediction | N/O/V/B matched by name. Raw, calibrated and target-adjusted probabilities carry effective source priors. Experts publish beta levels, adding the reference back when fitted to corrections. Forecasts identify signal, target, horizon, method, source and availability; no position clipping. |
| Instruction / execution | Formation and valid execution closes, target, limits and band. Orders, fills and holdings are distinct. Ratio/band use SPY dollars per stock notional; SPY shares are short-positive. Monetary amounts, prices, quantities, decimal returns and basis-point costs retain distinct units. |
| Evaluation | Independently scheduled keys accompany outcomes and protocol/source identity. Expected unavailability, abnormal missingness and omitted calculations differ. Retain per-observation results for independent summary changes. |

Changing values, schema, versions or weights after binding an artifact is
checked at delivery. New features require a new specification and downstream
refits, not changes to execution/evaluation. A model owns its fitted transforms.
Software compatibility does not establish statistical validity.

## Dependency Boundaries

Python imports point from a consumer to the public contracts it needs:

- Provider access is independent of `hedging`. Only real-data acquisition uses
  provider clients; observation, estimation and replay calculations are offline.
- Domain has no research implementation dependencies. Reference uses domain.
  Simulation contracts use domain. A DGP uses its own helpers/calibration;
  calibration may consume public reference results.
- Samples use domain and simulation contracts. Model contracts use domain and
  the supplied reference feature vocabulary; training assembly may use samples.
  Inference cannot import truth, generators or training assembly.
- Concrete models may use prediction contracts, verified populations and common
  fitting helpers, but cannot import another model's implementation. DGP owners
  likewise cannot import another DGP's internals. Internal files of one owner
  may depend on one another.
- Probability calibration and combination use prediction records, not fitted
  algorithms. Decision uses forecast contracts. Execution and Ledger each use
  accounting records and cannot import or call each other.
- Replay coordinates Execution and Ledger. Evaluation consumes public result
  tables and domain identities, never model/account implementations. Notebooks
  call these owners; owners never import notebooks.

Imports are acyclic and cause no network access, provider connection, research
output writes or job submission. Public changes update callers, examples and
relevant tests together. Internal changes do not require unrelated owners to change.

## Architectural Invariants

1. Observe at close t, execute at t+1, first complete return at t+2. Horizons
   2/3 count market sessions. Computation cutoff and permitted initialization
   history are separate.
2. Labels, future beta, family roles, seeds and mechanism-coded path identities
   never enter inference features. Related paths remain in one frozen role.
   Training, tuning, calibration and final evaluation are distinct.
3. Prior correction uses the population represented by calibrated probabilities.
   Named states and source/target priors are explicit. The research design
   determines the valid probability protocol.
4. Ledger alone owns actual holdings/cash. Replay books corporate actions and
   prior-holding gains before close fills/costs and end state. No trade does not
   mean no economic event; missing valuation is not zero loss.
5. Initialization, liquidation and hard limits override ordinary bands. Stale
   unfilled instructions expire. Each method/band has independent account state.
6. Share accounting needs prices and economic events. Total returns alone
   support only labeled idealized return replay. Neither may double-count
   distributions or apply new holdings to earlier returns.
7. Evaluation follows prespecified populations and economic protocols. A/B may
   use different units and resampling. Dropping missing outcomes cannot replace
   coverage reconciliation.

These address concrete counterexamples: skipping a missing session changes a
forecast horizon; calibrating on validation data leaks information; splitting
related paths gives false independence; applying close fills to earlier returns
changes P&L.

## Extension Points

Fit another classifier in a notebook and publish `Probabilities`, or publish
`ExpertLevels` / `Forecasts` from an independent beta model. Calibration,
combination, decision and replay remain unchanged. Reusable implementations
can live under `models/<owner>.py` or `models/<owner>/`; private file organization
is local to that owner.

A causal feature producer accepts observable history/reference outputs, declares
its columns and version, and feeds the same sample/Signals boundary. Demonstrate
future-perturbation invariance and keep metadata out of predictors. An independent
DGP returns `SimulationOutput` with requested lives, source and separate truth.
Changing DGP or feature specification invalidates dependent fits/calibration
even when interfaces remain compatible.

Notebook parameters select windows, transforms, regularization, priors, bands,
costs and scenarios. Reuse predictions when only trading assumptions change;
rerun replay when bands/costs or account rules change; reuse per-observation
results for permitted summary changes. New states, horizons or accounting rules
require research approval and contract changes. No registry, plugin system or
workflow engine is required.

## Verification

Import Linter's declarative contracts in `pyproject.toml` enforce dependency
direction and independent model/DGP owners, discovered through wildcards.
Architecture tests retain public-symbol access, isolated imports and exact
module-cycle checks using Grimp and the standard library: sibling-cycle
contracts do not cover parent/child cycles. Project imports must be statically
visible, including ordinary imports inside functions; dynamic SDK loading stays
inside provider adapters. Lazy public exports are also checked at runtime.

Pyright checks public contracts and their principal callers incrementally in
`basic` mode. It does not validate DataFrame fields or research semantics.
Runtime contract tests check clocks, source, schema, completeness and mutable
records; independent arithmetic and future perturbations check causality,
alignment, priors and accounting.

The synthetic notebook and integration tests exercise an alternative model and
feature through shared prediction, replay and evaluation. Independent DGP and
parameterized replay tests protect the other extension points. The shared check
script runs Ruff, Import Linter, Pyright, pytest and Coverage; passing them
does not establish economic effectiveness or validate real-market data.

This map draws on [rust-analyzer](https://rust-analyzer.github.io/book/contributing/architecture.html)
and [ARCHITECTURE.md](https://matklad.github.io/2021/02/06/ARCHITECTURE.md.html).
[Qlib](https://github.com/microsoft/qlib/blob/main/docs/introduction/introduction.rst)
illustrates independently usable research components;
[harness engineering](https://openai.com/index/harness-engineering/) motivates
executable boundaries. Their broader platform machinery is outside this project.
