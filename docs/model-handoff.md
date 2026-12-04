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
are available from `hedging.domain.MECHANISMS` without importing simulation.

| Producer | Payload and interpretation |
| --- | --- |
| Model A | One probability vector per signal, shared by both horizons. Use four named states `N`, `O`, `V`, `B`. `raw` identifies the classifier output. `calibrated` identifies the probability calibrator and its effective source prior. `target_adjusted` also identifies the target prior and adjustment rule. An available vector has finite nonnegative masses summing to one within numerical tolerance. |
| Model B | One conditional **beta level** for each signal, state, horizon and target session. An owner fitting a correction adds the same row's `beta_before` exactly once before publishing. Expert inputs are shared features. Probability estimates enter only at combination. |
| Combination | Match the target-adjusted probabilities and beta levels by named state on the same signal and source. Compute their weighted sum for the requested target. Preserve the model, calibration, target-prior and component identities. |
| Direct benchmark | Use the same feature specification and horizon-specific sample protocol. Fit to levels or reconstruct levels from corrections. Use the designated target-prior comparison weights and retain the underlying training population for each horizon. Publish the same forecast fields as combination. |

The common forecast identifies `source_id`, `clock_id`, `series_id`,
`method_id`, `signal_session`, `horizon`, `target_session`, `status` and
`beta_level`. The horizon counts exchange sessions from the signal close.
Use `hedging.models.api.forecast_grid` to project the verified signal delivery onto that clock.
An available beta level is finite, dimensionless and unclipped. Prediction
and evaluation reject date or duration values in beta fields. Carry an
explicit reason and a missing value when a forecast is unavailable. Record
unavailable expected keys for coverage. Conflicting source versions, duplicate
keys or an incompatible probability stage invalidate the join. A missing
positive-mass component makes the mixture unavailable under the supplied
components. Any fallback needs its own prespecified method and provenance.

### Prior metadata

Publish the classifier's measured `training_prior` and the calibrator's
`calibration_effective_prior` as separate named class vectors. Models and
forecast evaluation require one numeric mass per named state, finite and
nonnegative, summing to one. Retain the admitted sample and weighting protocol
for each. Verify class support and matching effective priors before accepting
the first-stage fit. The adjusted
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

## Compose reusable model components

Run the Python blocks in the [reference and simulation guide](reference-simulation.md) first. They create small synthetic families, causal features, an independent forecast clock and a frozen plan. The parameters and IDs below describe an engineering example. A formal experiment supplies its own versioned choices.

```python
from hedging.models import Experiment, Signals
from hedging.models.training import prepare_population
from hedging.models.methods.state import fit_classifier
from hedging.models.methods.conditional_beta import fit_experts
from hedging.models.methods.direct_beta import fit_direct
from hedging.models.methods.state import LogisticClassifier, GaussianNaiveBayes
from hedging.models.methods.regressors.ridge import RidgeRegressor
from hedging.models.methods.calibration import fit_temperature
from hedging.models.prior_adjustment import adjust_prior
from hedging.models.combination import combine_forecasts

experiment = Experiment("toy-M3", plan.plan_id, family.dgp_id, family.dgp_version,
                        feature_spec, "toy-equal-base-weights")

def population_for(role):
    batches = []
    for owner, generated in families.items():
        if plan.family_splits[owner] != role:
            continue
        observable = generated.feature_artifact(observable_features, feature_spec_id=feature_spec)
        batch = build_samples(observable, generated.truth, generated.history.calendar, reference=observable,
                              plan=plan, path_ids=generated.path_manifest.series_id,
                              feature_columns=FEATURE_COLUMNS, first_signal=window[0],
                              last_signal=window[1], last_target=window[2])
        batches.append(batch)
    return prepare_population(batches, plan=plan, experiment=experiment,
                              role=role, windows=window, weights=1.0)

training = population_for("training")
calibration = population_for("probability_calibration")
predictors = ("beta_before", "market_excess")
inputs = dict(predictors=predictors)
algorithm, classifier_id = LogisticClassifier(regularization=0.2), "toy-logit-v1"
# Or: algorithm, classifier_id = GaussianNaiveBayes(1e-9), "toy-gnb-v1"
target = {"N": 0.4, "O": 0.25, "V": 0.25, "B": 0.1}
classifier = fit_classifier(training, algorithm=algorithm, model_id=classifier_id, **inputs)
experts = fit_experts(training, algorithm=RidgeRegressor(0.2), model_id="toy-experts-v1", **inputs)
direct = fit_direct(training, algorithm=RidgeRegressor(0.2), model_id="toy-direct-v1", target_prior=target,
                    target_prior_id="toy-prior", **inputs)
calibrator = fit_temperature(calibration,
                             [classifier.predict(s) for s in calibration.signals()],
                             training=training, training_rows=classifier.admitted, plan=plan,
                             calibrator_id="toy-temperature", temperature_bounds=(0.25, 4.0),
                             alignment="class_reweight")

# The input below uses observation-only features on a date clock, with no labels.
signals = Signals(real_features, observed.calendar, "toy-observation-source", feature_spec)
raw = classifier.predict(signals)
calibrated = calibrator.apply(raw)
adjusted = adjust_prior(calibrated, target_prior=target, target_prior_id="toy-prior")
mixture = combine_forecasts(adjusted, experts.predict(signals), method_id="toy-mixture")
direct_forecast = direct.predict(signals)
print(mixture.rows[["signal_session", "horizon", "target_session", "status", "beta_level"]].tail())
```

The same fit/predict calls accept alternative algorithms through construction bindings. Classifiers implement `ClassifierAlgorithm.fit` and return named `ClassifierPredictor.predict` probabilities; regressors implement the numeric interfaces in `hedging.models.methods.regressors`. Experts accept one algorithm or an exact `(horizon, mechanism)` mapping; direct models accept one algorithm or an exact horizon mapping. Each head fits independently.

`Signals.rows` may additionally carry `beta_before` as an observable reference anchor even when it is excluded from `feature_columns`. `reference_beta` exposes that anchor explicitly; correction heads and revision targets require it. Classifiers and direct level predictors do not.

The fitters accept the explicitly declared common feature delivery and select a prespecified list of observable predictors. Use the same declared information set for primary comparisons. Logistic and Ridge standardize their positively weighted training rows and retain an unpenalized intercept. Gaussian NB owns its unscaled weighted moments. No common lifecycle requires a particular preprocessing pipeline. Logistic minimizes weighted mean multinomial log loss with an L2 slope penalty. Each ridge head minimizes weighted mean squared error plus its specified slope penalty. A common rescaling of weights preserves the fitted values. Assign a new model ID when changing the algorithm, its settings, predictors or transformation, and refit the classifier's probability calibrator when switching classifiers.

The supplied fitters require complete predictors on each admitted row. The supplied conditional-beta method uses the prior reference beta to reconstruct levels from fitted corrections. An independent B method can publish conditional levels directly. A direct head fitted to levels only needs this reference when it is one of its predictors. Each head retains its eligible keys, actual base/effective weights and horizon. Direct heads measure their base priors separately after horizon and predictor admission, then reweight to the named target. For paired comparisons, take common available keys by task, measure their comparison-role prior and apply the same target-to-base weights to both methods. A single class prior for all horizons would change that comparison.

`FEATURE_COLUMNS` supplies the reference example's default schema. To add or
replace causal features, supply the same ordered `feature_columns` tuple to
`build_samples`, `prepare_population` and `Signals`, and assign a new
`feature_spec_id`. Keep `beta_before` for the current correction-supervision
protocol. Models select predictors from that declared schema and retain it with
the fit and probability calibrator; source/clock checks, forbidden truth fields and exact schema checks
remain active. Model-specific fitted transformations stay inside their owner.
The synthetic notebook demonstrates a new lagged-market feature and a separately
fitted Gaussian naive Bayes classifier through these public contracts.

Pass both verified populations and the frozen plan to first-stage admission.
`fit_temperature` checks `training_rows=classifier.admitted` against training
windows and checks its own calibration weights before fitting. An independent
method can call the same operation using its own per-window evidence:

```python
training.verify_first_stage_admission(
    calibration, plan=plan, training_rows=classifier.admitted,
    calibration_rows=calibrator.admitted, probabilities=calibrated,
)
```

Each audit table supplies `series_id`, `session`, `generation_id`, `clock_id`,
`family_id`, `mechanism`, `base_weight` and the actual `effective_weight` used
in the loss. The population supplies the default training weights. If a method
uses different loss weights, pass the prespecified `training_loss_weights`
series, keyed on the full training population, alongside its actual fit evidence. Admission checks row identity, class support, per-window weights,
disjoint families and innovation groups, and the measured effective priors.
Calibration can align using class-only reweighting on its admitted rows.
Independent producers can use the prediction records and combination arithmetic
directly; formal first-stage experiments also perform the fit acceptance above.

A simulated signal carries its producer stamps. A different evaluation DGP requires an explicit `Signals(..., transfer_id=...)` linked to a separately specified transfer study. Real inputs carry their observation version, feature specification and market clock. Model matrices admit the named observable columns alone. Fitted rows, probability rows and expert rows retain missing statuses for the expected economic keys. `Forecasts.rows` exposes the same nine delivery fields for the direct and combined methods. `Forecasts.provenance` identifies the components and population that produced the forecast.

`Probabilities`, `ExpertLevels` and `Forecasts` bind their normalized rows and
metadata at construction. Their `content_id` identifies that delivery separately
from the fitted `model_id` or `method_id`. Public consumers call `verify()` before
using it; callers deriving a delivery with `dataclasses.replace` must likewise
verify the original first. To publish revised predictions, explicitly construct
a new artifact from copied rows and declared provenance. In-place edits to a
published artifact are rejected, including edits to nested forecast provenance.

`hedging.strategy.hedge_instructions(forecasts, strategy_id=..., hedge_id=..., band=..., limits=...)` publishes an instruction for the next session from the two-session forecast. `revision_targets(forecasts, limits=...)` computes A's common-start target using the preceding signal's three-session forecast for the same date. Event selection, fills, actual positions and performance belong to the experiment and replay stages.


For trusted empirical calibration and fitted-model pickles saved before this
package layout, use `hedging.legacy_pickle.load_research_pickle(stream)` after
checking the file against its recorded hash. This opt-in reader resolves the
archived class paths. Keep the original files and manifests. Reproduce historical
checkpoints with their recorded source revision and executed notebook. Stored
prediction and Gaussian-family content seals can include serialized class paths;
verify those deliveries under their original version before reissuing them.

### Hand off a reference or fitted forecast to replay

A fitted forecast keeps its experiment and verified training population. For the
historical reference, `hedging.models.methods.reference_forecast.reference_forecasts` accepts a
`ReferenceResult`, a separately supplied forecast calendar, a version of the
source observations, a reference specification and method ID. It carries the
signal-close updated beta over both horizons. Supply `signal_keys` for a
planned subset after a longer initialization. The observation-only
`ReferenceInputs` carries the pre-update beta for A and the post-update
beta for prediction. Its forecast retains the reference rule and has no fitting
experiment or training population. Both producers publish the same economic
keys, level, status and clock.

If the notebook already has dated pre- and post-update levels, pass its
`ReferenceInputs` to `hedging.models.methods.reference_forecast.carry_forward_levels`
with the method ID and any recorded provenance. Both entry points use the same
carry-forward and availability rules.

Pass either result directly to `hedging.strategy.hedge_instructions` or
`revision_targets`. Import the supplied fitters from
`hedging.models.methods.state`, `hedging.models.methods.conditional_beta` and
`hedging.models.methods.direct_beta`, respectively, for the classifier,
conditional beta and direct beta fits.
A new owner can publish `Probabilities`, `ExpertLevels` or `Forecasts` through their stable
contracts without importing another fitter. A status is a nonempty text label
whose value determines availability regardless of its pandas storage type.
For held-out simulations,
`TrainingPopulation.evaluation_targets(plan)` exports independently verified
target rows for evaluation. Operational prediction continues to accept only
observables. See the [synthetic notebook](../notebooks/synthetic-replay.ipynb).
