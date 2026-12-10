# Research Software Architecture

This is the code map and boundary contract for collaborative hedge research.
The stable core owns data meaning, clocks, sample integrity and accounting.
Reusable research components own validated algorithms and fitted state;
notebooks select, configure and compose them. Boundaries follow knowledge and
reasons for change, so ordinary research choices stay local to their owners.
The [research design](research-design.md) is authoritative for mathematics,
samples and statistical protocols. Commands belong in the [README](../README.md).

## Architecture Skeleton

```text
src/
  finance_data_access/     provider configuration, connections and requests
  hedging/
    domain/                observations, market clock and mechanism identities
    real_data/             CIZ adaptation, fixed cohort and study preparation
    reference/api.py       reference result and method specification
    reference/methods/     EW estimation and its shared EW arithmetic
    features/api.py        ordered observable schema and example defaults
    features/methods/      candidate causal feature producers
    simulation/api/        SimulationOutput, FamilyRequest and run_monte_carlo
    simulation/methods/    concrete generating laws; Gaussian owns its calibration
    samples.py             frozen family roles, path lives and aligned supervision
    models/
      api/                 inputs, named probabilities, conditional levels, forecasts
      training.py          verified role populations and first-stage admission
      prior_adjustment.py  label shift using measured calibration priors
      combination.py       named probability-weighted beta levels
      methods/             state, conditional/direct beta, calibration, reference
                           forecasts and reusable regression algorithms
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

For Reference, Features, Simulation and Models, `api` owns the shared contracts
and their validation. Simulation also owns the generator-independent Monte Carlo
runner in `api`. The package root re-exports common names for notebooks. Both
import paths resolve to the same objects. Symbols declared in a
public module's `__all__` may also be imported through that module's path; an
algorithm need not be re-exported at the package root. Underscored helpers,
private attributes and fitted estimator internals are not cross-owner APIs.
A model or DGP may occupy one file or a package with internal helpers. File
count does not define a subsystem boundary.

## Module Ownership

| Owner and public entry | Owns | Does not own |
| --- | --- | --- |
| `finance_data_access.DataAccess` and adapters | Explicit provider requests and client lifecycle | Cohort selection or research cleaning |
| `hedging.domain`: `TradingCalendar`, `ObservationHistory`, `PairSelection`, `prepare_observations`, `MECHANISMS` | Observation facts, information availability, clock, N/O/V/B names and validation of named prior masses | Selecting prior weights, estimator readiness or trading decisions |
| `hedging.real_data`: `prepare_ciz_observations`, `load_study_observations`; public cohort modules | Provider flag interpretation, identity checks, session preparation and fixed-cohort verification | Reference estimation or simulation |
| `hedging.reference` | Reference result, estimator specification and permitted observation window | Feature schema or simulation truth |
| `hedging.features` | Ordered observable feature declaration and default example vocabulary | Fitted model transformations or supervision |
| `hedging.simulation` | `FamilyRequest`, `FamilyGenerator`, `SimulationOutput` and the `run_monte_carlo` entry point | A particular generating law |
| `hedging.simulation.methods.gaussian` | Gaussian calibration, innovations and state mechanisms | The shared generator contract |
| `hedging.samples` | Frozen family roles, expected sample schedule, target alignment and delivery completeness | Fitting, model transforms or real inference |
| `hedging.models` | `Experiment`, `Signals`, `ReferenceInputs`, `Probabilities`, `ExpertLevels` and `Forecasts` | Estimator parameters, transforms or fitted state |
| Subpackages of `hedging.models.methods` | Concrete state, conditional-beta, direct, reference and calibration methods and their fitted state | Shared prediction formats or training admission |
| `hedging.strategy`: `revision_targets`, `hedge_instructions`, `replay_shares`, `replay_returns`; public accounting/execution/ledger modules | Targets, execution and accounting, each with a distinct owner | Re-estimating forecasts or selecting experiment settings |
| `hedging.evaluation` | Independent expected keys, coverage, losses, paired summaries and uncertainty | Selecting samples from performance or running models |
| Notebook | Explicit configuration, calls, artifact retention, comparisons and plots | Duplicated shared accounting or statistical algorithms |

Reusable computations belong in `src` when they need independent tests or
repeated use. There is no obligatory experiments package. Notebooks may start
from verified intermediate artifacts rather than regenerate their inputs.
Current producers record the settings and identities their consumers require.
Reproduce an archived experiment with its recorded code revision and inputs.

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
| Reference | Each row has a unique stock/session key within the permitted observation window. A before estimate uses only information available before that close. Each consumer specifies the estimates and coverage it needs. The EW method also reports residual, update and readiness diagnostics. |
| Features / `Signals` | Explicit ordered predictor columns and version, keyed by series and signal session. An optional `beta_before` anchor is separate from predictor selection; correction heads and revision targets require it explicitly. Truth, family/split identity and provenance cannot be predictors. |
| Simulation / samples | Observations and truth are separate. Source, DGP/version, clock and feature specification agree. Requested path lives and sample windows are independent of delivered rows. Frozen family roles prevent batch contamination; availability is target-specific. |
| Prediction | N/O/V/B matched by name. Raw, calibrated and target-adjusted probabilities carry effective source priors. Experts publish beta levels, adding the reference back when fitted to corrections. Forecasts identify signal, target, horizon, method, source and availability; no position clipping. |
| Instruction / execution | Formation and valid execution closes, target, limits and band. Orders, fills and holdings are distinct. Ratio/band use SPY dollars per stock notional; SPY shares are short-positive. Monetary amounts, prices, quantities, decimal returns and basis-point costs retain distinct units. |
| Evaluation | Independently scheduled keys accompany outcomes and protocol/source identity. Expected unavailability, abnormal missingness and omitted calculations differ. Retain per-observation results for independent summary changes. |

Simulation, supervised sample, population and prediction records bind content
at construction. Verify before consuming or projecting a published record;
explicitly construct a new record for revised data. Provenance strings alone
do not authenticate arbitrary external DataFrames. New features require a new
specification and refits, not changes to execution/evaluation. Models own transforms.
Software compatibility does not establish statistical validity.

## Dependency Boundaries

Python imports point from a consumer to the public contracts it needs:

- Provider access is independent of `hedging`. Only real-data acquisition uses
  provider clients; observation, estimation and replay calculations are offline.
- Domain has no research implementation dependencies. Reference uses domain.
  Simulation contracts use domain. A DGP uses its own helpers/calibration;
  calibration may consume public reference results.
- Samples use domain and simulation contracts. Model contracts use domain and
  the declared observable schema from `hedging.features`. Training assembly uses samples.
  Inference cannot import truth, generators or training assembly.
- Role lifecycles use prediction/algorithm contracts and fitting helpers, never
  concrete algorithms. Algorithm owners are independent, including siblings in
  a role package. Monte Carlo calls the supplied generator through `FamilyGenerator`.
  The Gaussian method composes its own innovations and state mechanisms.
  The explicitly compositional `simulation.methods.hybrid` owner may use the
  public numerical entry points of `simulation.methods.fixed_market`. This is
  a one-way dependency: fixed and diffusion do not import hybrid or one another.
  Hybrid generation must not require running a complete fixed control or
  intercepting its private random-number calls. Paired experiments supply
  verified treatment records explicitly; native and paired treatment conventions
  have distinct method identities. Further composition needs a declared import
  boundary rather than a blanket exception for all simulation peers.
- Probability calibration and combination use prediction records, not fitted
  algorithms. Decision uses forecast contracts. Execution and Ledger each use
  accounting records and cannot import or call each other.
- Replay coordinates Execution and Ledger. Evaluation consumes public result
  tables and domain identities, never model/account implementations. Notebooks
  call these owners; owners never import notebooks.

Imports are acyclic and cause no network access, provider connection, research
output writes or job submission. Public changes update callers, examples and
relevant tests together. Internal changes do not require unrelated owners to change.

### Concrete method locations

`simulation/methods/fixed_market` retains the fixed generating law and its
independent multi-stock background control. `simulation/methods/diffusion` owns
conditional DDPM training, checkpoint loading and standalone family generation;
its pilot and search specifications retain their different random/checkpoint
conventions. `simulation/methods/hybrid` owns empirical-body substitution and
joint FHS. FHS currently supplies backgrounds only, not an additional complete
N/O/V/B generator. There is no separate components layer.

State candidates live in `models/methods/state`: HGB, RBF approximation plus
logistic regression, MLP and random forest use the existing classifier protocol.
Tuning populations and searches are selected by callers. Feature computations
live in `features/methods`: `causal`, `market_residual_features`, and `glr` retain
distinct formulas, explicit grids and observable-only inputs. Window lengths and
predictor subsets are configurations, not separate implementations. Oracle
diagnostics are not predictor entry points.

`features/methods/peer_pooling.py` owns training-only stable peer selection and
fixed-weight observable evidence pooling. Its historical intervention screen
does not assign latent states to real data or replace the current classifier.
`features/methods/peer_beta.py` adds causal fast-versus-slow beta-change estimates
and partial pooling with a working cross-stock covariance. The active pooling
notebook compares matched binary HGB intervention diagnostics, using
`models/methods/state/hgb.py`; these binary outputs are not the four named state
probabilities consumed downstream. Paired increment-response evaluation lives
in `evaluation/pooling_beta.py`. Real historical beta and mechanisms remain unknown.
Dense EW supports explicitly unavailable stock observations without compressing
the calendar, and dense causal/evidence features use the existing keyed arithmetic.

Alarm, probability and background statistics belong to `evaluation/alarms.py`,
`probabilities.py` and `background.py`; paired uncertainty and summaries belong
to `evaluation/inference.py`. The active empirical-body notebook and synthetic
example select settings, call these owners, retain artifacts and display results.
They do not maintain copies of the statistical algorithms. The historical
baseline and robustness collections are outside this extraction. Archived
executable comparisons remain bound to their recorded source and input identities.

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

A notebook may supply its own family generator to `run_monte_carlo`, publish
either `Probabilities` or `ExpertLevels` for `combine_forecasts`, or send a
complete `Forecasts` directly to decisions. Public domain packages and their
downstream consumers can execute in a process with candidate methods blocked.
Select a supplied estimator or generator explicitly from its `methods` package.
Algorithms own fitted transformations and settings. Training, priors and
simulation provenance must agree with the experiment being run.

Each reference consumer requires its own observable columns. The default
features consume a prior beta standard error; a carry-forward forecast only
needs the two beta levels and their keys. Candidate readiness diagnostics
remain available to experiments that use them. Fit acceptance uses the
verified training and calibration populations, their actual loss windows
and weights, the frozen family roles and shared-innovation groups. The
[model handoff](model-handoff.md) specifies the calls and units.

A causal feature producer accepts observable history/reference outputs, declares
its columns and version, and feeds the same sample/Signals boundary. Demonstrate
future-perturbation invariance and keep metadata out of predictors. An independent
DGP returns `SimulationOutput` with requested lives, source and separate truth.
Compatible laws compose innovations and N/O/V/B mechanisms independently; a
B-only change preserves other mechanisms and shared draws. Alternative laws
declare distinct source versions and retain shared-innovation family identity.
Changing DGP or feature specification invalidates dependent fits/calibration
even when interfaces remain compatible.

Notebook parameters select windows, transforms, regularization, priors, bands,
costs and scenarios. The empirical notebook records the same settings its workers
execute and use to identify reusable checkpoints. The development run publishes the feature
version with its reference and feature settings. Training and real-data replay consume
that specification. Changing how features are built requires a new version. Reuse predictions when only
trading assumptions change;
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
