# Stock–SPY Hedge Research Architecture

This document records the agreed software boundaries for the first-stage
study. The [research design](research-design.md) defines the mathematics,
sample, trading rules and evaluation protocols. The [README](../README.md)
tracks implementation status. The package layout at the end is a proposal.

## Architecture Goals

Each calculation has one owner and exposes a result another researcher can
interpret without knowing the algorithm that produced it. A model developer
can replace a classifier, for example, while the conditional beta models and
forecast consumer keep their interfaces. The replacement still needs new
calibration and validation. Shared identities, clocks and hand-calculated
examples let teammates develop those components on separate branches.

## Logical Data Flow

The arrows show the movement of observations and research artifacts. The
reference and feature computations used on real and simulated histories are
the same. Sample roles determine which histories each stage may read.

```mermaid
flowchart TD
    D["Real data preparation and fixed cohort"] --> R["Development observations and reference estimates"]
    R --> C["Simulator calibration"]
    C --> S["Simulated paths"]
    S --> Z["Observable returns to reference estimates and features"]
    S --> T["Separate truth and path-family identities"]
    Z --> J["Align by path, signal session and target session"]
    T --> J
    J --> M["Fit classifier, probability calibration, beta models and direct benchmark"]
    D --> H["Real observable history to reference estimates and features"]
    H --> F["Inference and unclipped forecasts, including benchmarks"]
    Z --> F
    M --> F
    F --> A["Experiment A: common-start revision"]
    H -->|Common event and prior reference beta| A
    F --> B["Experiment B: sequential replay"]
    D --> K["Realized returns and execution or valuation facts"]
    K --> A
    K --> B
    F --> V["Known-truth simulation evaluation"]
    T --> V
    S -->|Realized simulated returns| V
    A --> E["Coverage, paired comparisons and inference"]
    B --> E
    V --> E
    Q["Expected keys from cohort, calendar, accepted events or held-out paths"] --> E
    E --> P["Reporting"]
```

Development uses real observations to calibrate plausible simulator parameters.
Independent simulated histories supply supervision. The fitted functions
then operate on observable histories alone. The state method and direct or
regression benchmarks meet at the same forecast boundary. Experiments pair
forecasts and realized outcomes from the same series and data source. Using a
beta mean as a first-stage hedge target depends on the
[conditional-moment assumptions](research-design.md#from-predictions-to-a-hedge-target).

## Module Responsibilities

| Responsibility | Boundary and ownership |
| --- | --- |
| Data access and research preparation | `finance_data` owns provider configuration, connections and requests. Research preparation owns cohort membership, session alignment, return definitions and the interpretation of provider flags. It supplies observable histories for estimation and separate market facts for execution and valuation. See [data access](data-access.md#structure-and-scope). |
| Reference estimation and feature engineering | The reference estimator owns its sequential state and computes each prediction residual once. Feature engineering consumes observable history and reference outputs to produce causal features and the common event indicator. |
| Simulator calibration and generation | Calibration uses real development observations and reference outputs. It counts each SPY session once and keeps each stock's month-end beta paired with its residual scale. Generation combines these estimates with explicit scenario assumptions and returns observable paths and separate truth. Comparisons of simulated and development features diagnose simulator fit. |
| Sample construction and model fitting | Sample construction assigns whole path families to splits under the run protocol, aligns observations with truth, and determines target availability. The classifier and conditional beta models each own their fitted parameters and model-specific transformations. Probability calibration uses its designated simulation group. The direct beta benchmark uses the common sample protocol. |
| Prediction and hedge decision | Prediction Combination combines probabilities and conditional means for one target date. Benchmarks can provide forecasts directly. Experiment A builds a revision from a common starting hedge. Experiment B's Hedge Decision forms a target instruction. Both apply the common position limits at the point specified by their experiment. |
| Execution and ledger | Execution consumes a read-only pre-trade snapshot, the valid instruction and market facts, and returns orders and modeled fills. The ledger alone owns shares and cash. It books economic events, costs and fills, and provides exposures and valuation status. Each stock, method and band has independent account state. |
| Experiments, evaluation and reporting | A owns per-event, per-horizon losses. B owns replay and per-stock, per-return-interval results. Evaluation checks coverage and pairs observations before computing metrics and uncertainty. Reporting presents evaluation products. |

## Software Dependencies

The run entry point calls preparation, fitting, prediction, experiments and
evaluation with explicit inputs or artifact references. For example, data flow
from the provider adapter into research preparation, while the Python import
points from research acquisition to `finance_data`. Provider adapters remain
independent of the study. Reference estimation and feature calculation accept
observations directly, so both real and simulated histories can use them offline.
Feature engineering and baseline simulator calibration each consume reference
outputs independently. Neither calls the other.

Producers and consumers share the meaning of a record without importing each
other's implementations. The training workflow joins features and simulation
truth and passes eligible examples to the fit routines. The classifier and
conditional beta models can be fitted and called independently. Real inference
uses the fitted functions, their transformations and the applicable probability
rules. Execution reads a snapshot supplied by the replay caller. The caller
passes fills back to the ledger. This ordering keeps the two components
independent. Evaluation consumes experiment records without importing model
or account implementations.

A validation finding can prompt orchestration to run a revised specification
under a new identity. The simulator, evaluator and reporting code have no
reason to invoke model training in response to a result. Imports have no
provider, job-submission or output-writing side effects.

### Public interfaces and dependency rules

The ownership and direction rules in this section apply to production callers.
The physical layout at the end is a proposal. Data flowing from calibration
to generation requires a compatible calibration record. It does not require
the generator to execute or eagerly import the calibrator.

| Contract owner | Supported consumer interface | Allowed dependencies |
| --- | --- | --- |
| Provider access | The selected exports in `finance_data.__all__` | Adapter internals can share provider lifecycle code. Only research acquisition imports the provider package. Providers have no dependency on `hedging`. |
| Preparation and observations | The documented `hedging.panel` preparation functions, `hedging.universe` cohort functions, and `hedging.observations` calendar, history and explicit pair selection | Acquisition and preparation interpret study inputs. Operational observation and calendar code stays independent of provider, model and simulation implementations. |
| Reference and features | `hedging.reference` owns fit settings, sequential results and the named observable feature vocabulary | Reference consumes observations. Feature construction reuses the error already computed at the signal close. It has no access to simulation truth, training or execution. |
| Simulation | `hedging.calibration` owns the development calibration record. `hedging.simulation` owns the paired generation, path manifest and training-side source stamps | Calibration consumes observations and reference output. Generation consumes the calibration record and constructs observable histories. Its type-only calibration import is allowed. Training-side feature production passes only history to the supplied feature function. |
| Supervision | `hedging.samples` owns the frozen sample plan, split assignment, alignment and delivery reconciliation | It accepts declared features, truth and a shared trading calendar. It has no dependency on a concrete estimator, generator or model. Real inference has no dependency on supervision. |

Use the documented module paths directly. The existing provider package
exports serve several external callers. The `hedging` package initializer
remains lightweight: importing its name gives callers no reason to load
pandas, fitting or training code. Imported convenience names, underscore
helpers, internal frames and simulator random streams carry no compatibility
promise. The [observation guide](observations.md) and [supervision
guide](reference-simulation.md) show the supported calls.

Module owners may replace internal algorithms against the same contract.
Changing the meaning of a key, unit, clock, availability, source boundary or
accepted public interface requires an impact review and agreement before
changing the baseline. Update producers, callers, guides and shared fixtures
together and identify which research products require regeneration. A new
module must declare its permitted imports. Model owners can share data
contracts without importing another candidate's fitting implementation.

## Interface Contracts

**Observations and reference state.** Identify the stock or simulated path,
market session, return interval and time the information became available.
Stock and market inputs are simple total returns less the risk-free return
for the same interval, expressed as decimals. Keep market and stock availability
separate. During a stock suspension, market sessions still count toward the
forecast horizon. A multi-session stock return leaves the single-session
observation missing. Preserve the facts and reasons needed to distinguish
observation validity, common estimation eligibility, estimator readiness,
tradability and valuation availability. Provider-specific codes are interpreted
at the preparation boundary.

The reference output distinguishes the estimate and scale available before
the current observation, the current prediction residual, and the estimate
after the permitted update. It records when an estimate is unavailable or an
update was skipped. Features use the prior state to assess today's innovation.
Month-end simulator calibration can use the updated beta and summarize the
same residual series over its own window. See [reference estimation and
simulator calibration](research-design.md#reference-estimation-features-and-simulator-calibration).

**Supervision and forecasts.** Each simulated trajectory has a unique path ID.
Join signal-session features to the generating label for that path. For beta
supervision, look up the same path's true beta at the target session, counting
the horizon in market sessions.
Use the family ID to keep related trajectories in the same training, tuning,
probability-calibration or final-evaluation group. Retain the raw future beta,
the matching prior reference beta, the generating mechanism and availability
for each target. The mechanism label describes the path, including its quiet
sessions. A path near its end may supply a class label and a two-session target
while its three-session target is unavailable. Methods compared on the same
prediction task follow the same sample protocol. Family and truth fields stay
outside operational features.

Conditional models publish beta **levels** keyed by mechanism (N, O, V or B)
and horizon. A model fitted to corrections adds back the reference beta from
its own signal date. Distinguish raw probabilities, calibrated probabilities
with their effective source prior, and probabilities adjusted to a named target prior.
The combination receives the last of these and matches mechanisms by identity.
All methods identify the series, method, signal session and target session on
their unclipped forecast. Fitted transformations accompany the model that
needs them at inference.

The [model handoff](model-handoff.md) specifies the records and hand-calculated
examples for the three M3 owners. The classifier fit records its measured
training prior. Probability calibration records its own effective source prior
and checks first-stage alignment against the training prior. Prior adjustment
reads the source from the calibrated artifact and records the target prior.
Each direct head records its eligible training population and base prior by
horizon. The [research protocol](research-design.md#effective-priors-and-probability-adjustment)
defines the weights, support checks and transfer assumptions.

**Instructions and account results.** An instruction identifies the strategy,
instrument, formation close, valid execution close, target ratio and band.
The ratio and band use SPY dollars per dollar of stock notional. Positive SPY
shares denote a short position in this study. Orders describe requested
trades. Fills record executed quantities, prices and costs under the stated
backtest convention. Retain the return interval, beginning exposures,
execution and valuation status, and the units of turnover, fees and P&L.
Gross squared-return loss, costs in basis points and after-cost P&L remain
separate measures.

### Four counterexamples that constrain the interfaces

1. **A probability can carry the wrong prior.** Suppose mechanism B accounts
   for 25% of weighted training windows but 10% of an unweighted calibration
   sample. Applying a prior correction with a 25% denominator to probabilities
   calibrated to the 10% population distorts the mixture. Record the effective
   source prior, align calibration sampling or weights with it, and check target
   class support. Fit or select direct beta comparisons with matching horizon
   and target-prior weights. See [simulation-trained models](research-design.md#simulation-trained-models)
   and [benchmark comparisons](research-design.md#benchmarks-and-final-evaluation).
2. **A forecast can fit within a split while its score crosses the boundary.**
   In A, pair the three-session forecast from `t−1` and the two-session forecast
   from `t` for the same `t+2`. Take their unclipped difference, add it to the
   common old hedge derived from the pre-event reference beta, then apply limits.
   A five-session score extends through `t+6`. Select common events causally
   under the cooldown rule, then check the entire scoring window and record
   exclusions. The result measures a
   fixed-coefficient revision. See [Experiment A](research-design.md#experiment-a-common-start-revision-diagnostic).
3. **Equal total returns can lead to different orders.** For one SPY share
   short, a price rise from USD 100 to USD 102 and a flat USD 100 price with a
   USD 2 dividend both imply a 2% total return. The price rise changes pre-trade
   share value. The dividend creates a cash obligation. Identify replay capability
   on each result. A return-only study reports idealized returns and a turnover
   proxy. A share-and-cash replay requires verified prices, corporate actions,
   dividends and exit information, with each cash flow booked once. See
   [trading and accounting](research-design.md#automatic-trading-and-accounting).
4. **Intersecting two result sets can hide an observation both methods lost.**
   Evaluation receives the expected stocks and sessions or accepted events
   independently of method outputs. It reconciles expected and received keys,
   distinguishing a documented exclusion, unexpected missing data and an
   omitted calculation. A valued no-trade day still contributes. For B, the
   unhedged comparison uses the same actual beginning stock exposure and dates.
   Compare on common support and report coverage. See [Experiment B](research-design.md#experiment-b-full-sequential-strategy).

## Orchestration

The outer workflow selects the split protocol and input versions, passes each
stage its designated data, and records outputs. Formation data establish the
cohort and permitted initial history. Development data supply simulator
statistics. Once candidate
forecasts and replay rules are ready, a development-period zero-band replay
informs candidate bands. Validation compares paths under the prespecified
selection protocol. Freeze models, priors, rules and evaluation settings
before independent simulation and real holdout evaluation. Reference statistics
and positions continue their sequential updates during the holdout.
See [data splits](research-design.md#data-splits-and-information-time) and
[validation and freezing](research-design.md#development-validation-and-freezing).

Experiment B owns the inner clock. At the `t+1` close, settle the ending
interval on its beginning exposures and process applicable corporate actions.
Give Execution the split-adjusted pre-trade snapshot, current market facts
and the instruction formed at `t`. Apply initialization, liquidation and
hard-limit rules before ordinary band rebalancing. When both legs can trade,
restore the stock leg to its fixed notional. For ordinary SPY rebalancing,
retain actual shares within the band and trade to target outside it. If either
leg cannot trade, retain positions and let that instruction expire. Book fills
and costs once. The resulting exposures first affect the full interval ending at `t+2`.
Today's forecast can form a new instruction for the next execution opportunity.
Experiment A uses common events, pre-event reference estimates, forecasts and
realized returns and can run independently of this replay.

## Artifact Lifecycle

Record each reusable artifact's input versions, applicable sample or path
families, method and settings, seed where used, code revision and direct
upstream artifacts. Useful handoffs are the development calibration table,
simulation specification, aligned samples, fitted models and transformations,
dated forecast components and combinations, and per-observation results with
coverage reasons. Project data-access restrictions apply to intermediate and
rendered outputs as well as raw records. A caller can pass data in memory
or identify a saved artifact explicitly.

| Change | What can be reused and where work resumes |
| --- | --- |
| Reference rule or data definition | Reuse unaffected raw inputs. Recompute affected observations, reference estimates and features. A changed development calibration table propagates through simulated paths, fitted models and evaluation. |
| Classifier implementation | With unchanged features and sample protocol, reuse conditional beta forecasts. Refit or revalidate probability calibration, then recompute combinations, validation choices and dependent results. |
| Target prior | Reuse fixed calibrated probabilities and conditional means when their assumptions still apply. Redo prior adjustment and combination, match the direct beta fit and comparison weights, then revisit selection and replay. |
| Limits, bands, or execution timing | Limits can reuse raw forecasts but affect both experiments. Each changed band requires its own B replay and a check of turnover-based comparisons. Changing the execution clock requires rechecking supervision, forecast horizons and evaluation windows. |
| Evaluation or presentation | Reuse per-observation results when they contain the required exposures, outcomes and reasons. Recompute affected comparisons and intervals for a protocol change. Display changes can reuse evaluation products. Identify analyses added after final testing as exploratory. |

## Verification and Integration

Agree on small hand-calculated examples before developing separate components.
One observation fixture can exercise both real and simulated entry points,
including a missing stock session. Changing future returns or simulated truth
must leave earlier features unchanged. Two paths in one family with distinct
true betas should match their own truth and stay in the same split. Model
developers can test named one-hot probabilities and distinct conditional beta
levels against the same expected forecast. Experiment A can use a two-date fixture whose forecasts
share a target near a split boundary.

Execution and ledger developers can work independently from a snapshot and a
modeled fill. A short integrated replay with a fill, a suspension and a
dividend or split should reproduce beginning and ending exposures, fees and
interval P&L by hand. Omit an expected result for both methods to exercise
coverage reconciliation. Verify B's aggregation across stocks within each
date and then across dates, using the prespecified comparison set. A and B
can share statistical functions while retaining their own observations,
weights and uncertainty settings.

Land shared fixtures and their behavioral contracts with their callers.
Use synthetic inputs for integration on team branches and in CI. Follow the
checkout's [verification instructions](../README.md) and
[contribution process](../CONTRIBUTING.md#validation-and-data). Where the
shared Local Quality Checks entry point is available, CI and developers run
the same checks on their selected delivery sources and tests. Check that new contract tests
are included. Contract tests check software compatibility. Data coverage,
simulator adequacy and holdout performance require separate research evidence.

### Fitness checks by failure mode

| Check | Evidence provided |
| --- | --- |
| Static imports | Discover production modules under both roots, resolve project imports and check cycles, explicit allowed directions, type-only exceptions and named private imports. The historical pilot and baseline sit outside the production graph. |
| Import-time behavior | Import each public research entry in a fresh interpreter against this checkout. Check loaded modules and block observable Python I/O side effects. |
| Local contract and behavior | Use an independent clock, explicit windows, frozen path lives and a family map to reject lost sessions or paths, mixed versions and cross-role batches. Quiet-mechanism relabeling preserves observable keys, ordering and values. Changed future observations cannot change past features. |
| Integration | Execute the shared synthetic example through production entry points and the checks in the [model handoff](model-handoff.md#shared-fixture). Apply the same hand oracles to each future candidate adapter. |
| Research review | Review data permissions and vintages, matched effective priors, statistical assumptions and simulator adequacy separately. Reproducible local tests establish the measured software behavior. |

The shared quality entry point accepts explicit new delivery files before
they are tracked; see the [quality instructions](../README.md#local-quality-checks).
If Import Linter is adopted later, candidate contracts include a forbidden
transitive dependency from providers to research, a protected provider entry
for research acquisition, and forbidden provider dependencies from offline
research modules. Once separate model implementations exist, an independence
contract can cover classifier and experts. The same idea applies to execution
and ledger if they occupy separate modules. Function-level state ownership
inside a shared module needs a behavioral check. Keep prospective M3/M4
contracts out of the current module allowlist until their owners exist.

## Proposed Package Structure

Keep the two existing top-level packages. Within `hedging`, the following
grouping is a starting point for implementation. A row can begin as functions
in a single module. Split code when distinct callers or parallel ownership
give it an independent testable boundary.

| Location or proposed name | Contents |
| --- | --- |
| `src/finance_data/` | Existing provider adapters and connection configuration. |
| `src/hedging/` preparation modules | Build on the cohort, panel and path routines where their behavior matches the contracts. Keep provider-specific study queries here. |
| `src/hedging/reference.py`, `src/hedging/simulation.py` | Group reference estimation with causal features, and simulator calibration with path generation. Both use the same observation and trading-calendar conventions. |
| `src/hedging/samples.py`, `src/hedging/models/` | Centralize split and supervision alignment. Group fit and inference code by independently developed model, with simple forecast combination. Benchmarks use the same forecast contract. |
| `src/hedging/replay.py`, `src/hedging/experiments.py` | Keep execution and ledger operations separately testable in replay. Experiment functions coordinate the B clock or score A and can share a small position-limit function. The outer study entry point calls these functions. |
| `src/hedging/evaluation.py`, `notebooks/`, `tests/` | Pair and aggregate observations in reusable research code. Report sources present the products. Contract and integration fixtures live with the tests. |

Names, concrete record types, serialization and internal model algorithms
remain implementation choices. Initial settings, fallback behavior, execution
data availability and the risk–cost selection criterion remain research or data
decisions to validate and freeze before final evaluation. The
[implementation handoff](research-design.md#implementation-handoff) identifies
which existing components are candidates for reuse.
