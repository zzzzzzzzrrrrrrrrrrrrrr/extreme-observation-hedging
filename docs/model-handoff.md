# Model handoff and acceptance examples

This handoff defines the records that Model A, Model B and the direct benchmark
can exchange during M3. It applies to any candidate implementation. The
[research design](research-design.md#simulation-trained-models) owns the
research choices. The [M2 example](reference-simulation.md) produces the
observations, features and supervised samples used here.

## Inputs and access

At inference each model receives observable feature columns at the signal
close. The caller retains the series and session keys for reattaching
predictions. The common feature definition and its version belong to the
feature producer. Each model fits its own transformations on its training
rows, versions them with its fitted model and reuses them at inference.
Generation identities, split, family, mechanism, target availability and
future beta belong to the training or audit records. Selecting the declared
predictors by name keeps these fields and the row index outside the model
matrix.

| Simulation role | Permitted use |
| --- | --- |
| `training` | Fit parameters and transformations. A uses available generating labels, including quiet dates. B uses eligible future beta in the specified mechanism and horizon. The direct benchmark uses eligible future beta across mechanisms. |
| `tuning` | Compare candidates using the common sample and weight protocol for the same task. |
| `probability_calibration` | Apply the selected classifier and fit or assess its probability calibration on this separate group. |
| `final_evaluation` | Score frozen components on independent families. Only the evaluator receives outcomes for scoring. |

The caller delivers the designated rows to each consumer and retains the
frozen family-to-role assignment. Fitted artifacts identify the training
experiment, DGP, specification version and frozen plan. Calibration and
evaluation retain their actual populations and roles. Shared-innovation
variants travel together, including variants with different family names.
Record the signal window, task, horizon,
admitted keys and effective weights. M2 provides class, reference and
horizon-specific target availability. A correction target also requires a
usable signal-date reference beta. Missing predictors can coexist with an
available target. Declare the model's missing-predictor policy and reconcile
the eligible population for comparisons. Real inference takes observable
histories and fitted artifacts. Real development, validation and final
periods have the roles in the [split protocol](research-design.md#data-splits-and-information-time).

## Records exchanged by independent owners

Identify the source observation version, clock, feature specification, series
and signal session on every handoff. Use the agreed forecast schedule for
`clock_id` so different reference lookback windows can publish on the same clock. For supervised artifacts retain the
DGP, specification version, generation ID and split protocol. The outer
experiment links these to its scenario distribution and weights. A batch can
carry common metadata once.
Record the model, fitted transformation and any calibration or prior-rule
versions with their outputs. Combine components from the same training
experiment under the prespecified population and weighting protocol. A stress
test also records the evaluation DGP separately. Cross-DGP combinations
require a distinct transfer hypothesis and validation under the
[experiment protocol](research-design.md#experiments-across-generating-processes).
Consumers join by the component identities and economic keys. Row order and column position carry no meaning. The shared state names
are available from `hedging.mechanisms.MECHANISMS` without importing simulation.

| Producer | Payload and interpretation |
| --- | --- |
| Model A | One probability vector per signal, shared by both horizons. Use four named states `N`, `O`, `V`, `B`. `raw` identifies the classifier output. `calibrated` identifies the probability calibrator and its effective source prior. `target_adjusted` also identifies the target prior and adjustment rule. An available vector has finite nonnegative masses summing to one within numerical tolerance. |
| Model B | One conditional **beta level** for each signal, state, horizon and target session. An owner fitting a correction adds the same row's `beta_before` exactly once before publishing. Expert inputs are shared features. Probability estimates enter only at combination. |
| Combination | Match the target-adjusted probabilities and beta levels by named state on the same signal and source. Compute their weighted sum for the requested target. Preserve the model, calibration, target-prior and component identities. |
| Direct benchmark | Use the same feature specification and horizon-specific sample protocol. Fit to levels or reconstruct levels from corrections. Use the designated target-prior comparison weights and retain the underlying training population for each horizon. Publish the same forecast fields as combination. |

The common forecast identifies `source_id`, `clock_id`, `series_id`,
`method_id`, `signal_session`, `horizon`, `target_session`, `status` and
`beta_level`. The horizon counts exchange sessions from the signal close.
An available beta level is finite, dimensionless and unclipped. Carry an
explicit reason and a missing value when a forecast is unavailable. Record
unavailable expected keys for coverage. Conflicting source versions, duplicate
keys or an incompatible probability stage invalidate the join. A missing
positive-mass component makes the mixture unavailable under the supplied
components. Any fallback needs its own prespecified method and provenance.

### Prior metadata

Publish the classifier's measured `training_prior` and the calibrator's
`calibration_effective_prior` as separate named class vectors. Retain the
admitted sample and weighting protocol for each. Verify class support and
matching effective priors before accepting the first-stage fit. The adjusted
record identifies the target vector and the calibrated artifact whose actual
source vector supplied the denominator. Reject a target with unsupported
positive mass. Return an unavailable probability when the normalizing mass
is zero. The [prior protocol](research-design.md#effective-priors-and-probability-adjustment)
defines alignment and the interpretation of score-conditional probabilities.

Each direct head records its horizon, eligible training windows, base weights
and measured base prior. For paired simulated comparisons, retain the common
keys and weights for that role and horizon. See the [benchmark weighting
rules](research-design.md#benchmarks-and-final-evaluation).

## Shared fixture

The [synthetic fixture](../tests/fixtures/model-handoff.json) supplies two signal
records, staged probabilities, expert corrections, direct forecasts and
four complete `expected_forecasts` records. The fixture header supplies the
shared feature, clock and component identities. Model owners can load it with
`json.load`, give the observable `features` record to their inference adapter
and inject the supplied component outputs at the boundaries they consume.
These values exercise record adapters and combination; candidate fits on real
or simulated populations have separate statistical acceptance criteria.

- On clock `[100,101,104,107,112]`, the three-session forecast at 100 and the
  two-session forecast at 101 both target 107. The first calibrated vector
  has all its mass on B. The published B level and the combination are both
  `0.75 + 1.25 = 2`.
- At 101, the target-to-source prior ratios in N/O/V/B order are
  `(0.5,1,1.5,2)`. The calibrated masses give unnormalized values
  `(0.10,0.30,0.45,0.40)` with total 1.25. After normalization they are
  `(0.08,0.24,0.36,0.32)`. Adding the signal's 1.25 reference beta gives
  levels `(1,-0.5,2,3)`. The expected mixture is
  `0.08 - 0.12 + 0.72 + 0.96 = 1.64`. State maps use different orders to
  expose positional joins. The fixture deliberately uses unequal training
  and calibration priors to detect a consumer that reads the wrong source.
  A production first-stage fit with that mismatch would fail acceptance.
- The direct adapter must preserve its supplied levels of `-0.375` and
  `1.375` on the same two forecast keys under its own method ID. For
  `missing_expert_case`, withhold the O level on signal 101. Its weight is
  0.24, so the two possible O levels of +1 and −1 yield mixtures 0.48 apart.
  Preserve the forecast key with status `missing_expert` and a missing beta.
  A changed component source ID should fail the join even when dates coincide.

The [oracle check](../tests/test_model_handoff.py) exercises the M2 clock and
public feature vocabulary and checks the fixture by exact decimal arithmetic.
M3 component owners can compare their own outputs with the same stored values.
