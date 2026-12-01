# From observations to supervised samples

The [research design](research-design.md#reference-estimation-features-and-simulator-calibration)
defines the estimates, simulation mechanisms and targets. This example runs M2
from the project environment using synthetic data. All dates, selections,
windows, scenario parameters and split counts below are fixture choices.

## 1. Fit a reference on the permitted history

For a real run, pass the `history` from an authorized, calendar-bounded
[M1 study preparation](observations.md#read-the-saved-500-stock-study). The
caller supplies the versioned extract, permitted initialization and development
period, and the independently verified hedge identity (84398 for SPY).
Here one synthetic stock and hedge stand in for that input.

```python
import pandas as pd

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.reference import FEATURE_COLUMNS, FeatureSettings, ReferenceSettings
from hedging.reference import build_features, estimate_reference

days = pd.bdate_range("2013-01-22", "2013-02-01")
clock = TradingCalendar(days, previous_session="2013-01-18")
x = pd.Series([.01, -.02, .015, .005, -.01, .02, -.005, .01, .008])
noise = [.001, -.003, .002, -.001, .004, -.002, .003, -.004, .001]
market = pd.DataFrame({"session": days, "available_at": days, "status": "observed",
                       "excess_return": x})
stock = market.assign(series_id=11, excess_return=1.2 * x + noise, is_terminal=False)
observed = prepare_observations(clock, [11], stock, market, market_id="fixture-hedge")

measure = PairSelection(stock_terminal=True, stock_unknown=True,
                        market_terminal=False, market_unknown=False)
update = PairSelection(stock_terminal=False, stock_unknown=False,
                       market_terminal=False, market_unknown=False)
selection_for_calibration = measure
fit = ReferenceSettings(half_life=3, min_observations=3, shrinkage=.1)
z_spec = FeatureSettings(lookback_sessions=4, min_periods=2, fast_half_life=2,
                         slow_half_life=5, beta_shrinkage=.1, event_threshold=2)
ref = estimate_reference(observed, fit, start=days[0], end=days[-2],
                         residual_selection=measure, update_selection=update)
real_features = build_features(ref, z_spec)
print(ref.rows[["series_id", "session", "beta_before", "residual", "beta_after",
                "residual_status", "update_status"]].tail(2))
```

`estimate_reference` starts empty at the requested first close. At each close
it measures the current error against the prior intercept and slope and uses
the separate update rule to advance state. An eligible update can contribute
during initialization before a beta is available. The candidate uses EW
centered moments, slope shrinkage toward one and a refitted intercept. The default shrinks the slope by a fixed fraction. For the fixed penalty in
Step 5 of the pipeline, set `shrinkage=0, ridge_penalty=lambda_value`. The EW
weights sum to one and the penalty is in squared market-excess-return units.
The updated slope is (weighted covariance + penalty) / (weighted market variance
+ penalty), with the same readiness checks. Its
scale is the weighted RMS about the shrunk line. A zero scale can accompany a
measurable residual; its standardized value and event indicator are missing.
This candidate requires an identifiable unshrunk slope even at full shrinkage.

`build_features` returns signal keys and the economic inputs in
`FEATURE_COLUMNS`: prior beta and its candidate conditional standard error,
current standardized residual and market return, past residual lag correlation,
current market–residual product, past market volatility, the prior fast–slow
beta difference and the strict threshold event. Absent stock sessions remain
on the clock. Late releases never revise a past signal. Model-specific
transforms and missing-feature choices belong to the fitting protocol.

## 2. Calibrate the Gaussian baseline from development

```python
from hedging.simulation.calibration import CalibrationPeriod, CalibrationSettings, calibrate_simulator

period = CalibrationPeriod(initialization_start=days[0], residual_history_start=days[4],
                           development_start=days[4], development_end=days[-2])
scales = CalibrationSettings(window_sessions=4, min_residuals=3, require_month_end_pair=True)
cal = calibrate_simulator(ref, period=period, settings=scales,
                          selection=selection_for_calibration,
                          expected_market_id="fixture-hedge", source_id="fixture-v1",
                          artifact_id="fixture-calibration-v1")
print(cal.market_count, cal.records[["series_id", "session", "beta_after",
                                   "residual_count", "residual_sd", "sd_usable"]])
```

The reference retains an observation history restricted to the permitted
initialization through the development cutoff, with releases after that close
removed. Its predecessor and optional next scheduled session are calendar
labels. For real data, load the permitted facts at the M1 boundary as well. Stock
errors keep their own-close vintages. The market SD uses one eligible return
per development session known by the cutoff, irrespective of the number of
stocks. The calibration rule selects from previously measured residuals;
`residual_history_start` can explicitly admit initialization errors to the
trailing window. `require_month_end_pair` selects whether a carried beta can
serve as an anchor when the current pair is unavailable or excluded.

Each stock/month-end retains its updated beta, residual count, ordinary
sample SD, normal-consistent MAD and separate usability flags. Positive
finite scales are eligible for generation. If the clock ends before the
calendar month closes, supply `next_session` from the exchange schedule to
establish whether the last date actually ended the trading month. This needs
no market return from the next session.

## 3. Generate a family and reuse the observable path

```python
from hedging.simulation.gaussian import SimulationSettings, simulate_family
from hedging.samples import SamplePlan, assign_family_splits, build_samples, verify_sample_delivery

roles = assign_family_splits(
    ["f1", "f2", "f3", "f4"], seed=17,
    counts={"training": 1, "tuning": 1, "probability_calibration": 1, "final_evaluation": 1},
)
family_id = next(key for key, role in roles.items() if role == "training")
scenario = SimulationSettings(
    warmup_sessions=8, sample_sessions=12, residual_scale="residual_sd",
    outlier_probability=.1, outlier_duration=2, outlier_scale=2.,
    volatility_probability=.1, volatility_duration=3, volatility_multiplier=2.,
    beta_jump_probability=.1, beta_jump_sd=.2, beta_half_life=4.,
    risk_free_return=0.,
)
private_tokens = {"N": 17, "O": 42, "V": 5, "B": 63}
families = {name: simulate_family(cal, scenario, family_id=name, seed=39,
                                  path_ids=private_tokens) for name in roles}
n_closes = scenario.warmup_sessions + scenario.sample_sessions
scheduled_clock = TradingCalendar(range(1, n_closes + 1), previous_session=0)
plan = SamplePlan(pd.concat([f.path_manifest for f in families.values()]),
                  family_splits=roles, calendars=[scheduled_clock])
family = families[family_id]
training_ids = family.path_manifest.series_id.tolist()
sim = family.history
days_sim = sim.calendar.sessions
def observable_features(history):
    sessions = history.calendar.sessions
    result = estimate_reference(history, fit, start=sessions[0], end=sessions[-1],
                                residual_selection=measure, update_selection=update)
    return build_features(result, z_spec)

feature_spec = "example-reference-and-features-v1"
features = family.feature_artifact(observable_features, feature_spec_id=feature_spec)
```

The generator draws an eligible stock uniformly, then one of its eligible
month-ends uniformly. All variants use the same paired base beta and residual
scale, market realization and base residual draws. Scenario settings determine
within-mechanism shock arrivals, sizes, durations and decay. The requested tokens are private. Public path keys are scoped to the seeded
family, opaque and sorted independently of mechanism. Give model owners only
the designated observable inputs. A family ID and seed replay its draws. Each family gets a separate market realization. The path artifact
retains its settings, seed, sampled stock/month and direct calibration artifact ID.
Assign a new artifact ID when calibration settings or upstream inputs change. Simulation uses a zero
intercept; an impossible simple total return raises with its family and
session. Rerolling until a path passes would condition the simulation.

The `nonoverlap_signed` shock protocol supports the fixed parameter points
in Step 6 of the team pipeline. Outlier and volatility episodes accept an
arrival only when the previous episode has ended. Outlier shocks and beta
jumps take their specified absolute magnitudes with independent equiprobable
signs. Beta jumps remain possible every session. A settings object fixes each
mechanism's duration and magnitude for that point. A training experiment that
mixes points must specify the distribution over those settings. The original
`restart_gaussian` protocol retains its existing generation identity.

### Development pilot results

Pilot `d929437111258b0e` used 2005 for initialization and 2006–2014 for
development. Of the 500 original stocks, 489 provided usable month-end
calibration records. The [coverage audit](acquisition-audit.md) counts 825,001
valid stock–SPY return pairs in development. Requiring a known, continuing
status for both legs left 824,937 stock-days with a score under the 126-session
reference half-life. At each close, the standardized residual *u* measures
the stock's excess return relative to its fitted response to that day's SPY
excess return, using the preceding close's coefficients and residual scale.

| Population or shock duration | Stock-days with abs(u) > 3 | Event rate | Lag-one correlation of squared u |
| --- | ---: | ---: | ---: |
| Real development returns | 13,128 / 824,937 | 1.59% | 0.021 |
| Simulated stock-specific shocks, 2 days (central) | 145 / 16,128 | 0.90% | 0.316 |
| Simulated stock-specific shocks, 5 days | 274 / 16,128 | 1.70% | 0.561 |

Lengthening the simulated stock-specific shock from two to five days brought
the event rate closer to the historical rate, but made large residuals much
more persistent than observed. The other central event rates were 0.28% for
background, 0.67% for higher residual volatility and 0.29% for beta changes.
The next validation comparison will evaluate hedge error and turnover.

Each of the 24 settings reuses the same 32 path families (seed 5293).
All 768 family–setting combinations passed the simple-return bound check.
The [central comparison](results/development-pilot/central-vs-real.csv),
[empirical diagnostics](results/development-pilot/real-development.csv)
and [scenario results](results/development-pilot/sensitivity.csv) report
aggregate development diagnostics. The training distribution remains open.

The [reference notebook](../notebooks/development-reference.ipynb) produces
the calibration input from the project data. The
[pilot notebook](../notebooks/development-simulator-pilot.ipynb) points to
the original reference run, `1144d16ea065cc61`. When regenerating that input
on a different commit, set `reference_run` to the directory printed by the
reference notebook. Its run identifier includes the checkout revision.

## 4. Align targets for a model owner

```python
# These inclusive bounds are the fixture's declared protocol.
window = (9, 20, 20)
samples = build_samples(features, family.truth, sim.calendar,
                        feature_columns=FEATURE_COLUMNS, plan=plan, path_ids=training_ids,
                        first_signal=window[0], last_signal=window[1], last_target=window[2])
verify_sample_delivery([samples], plan=plan, path_ids=training_ids, windows=window,
                       feature_spec_id=feature_spec, feature_columns=FEATURE_COLUMNS)
target = samples.targets
two_day = target["beta_available_2"] & target["reference_available"]
X = samples.features.loc[two_day, list(FEATURE_COLUMNS)]
y_level = target.loc[two_day, "future_beta_2"]
y_correction = y_level - target.loc[two_day, "beta_before"]
print(len(target), len(X), target["beta_available_3"].sum())
```

This fixture yields 48 labeled signals, 40 two-session targets with a prior
reference beta, and 36 three-session targets. A class label describes the
whole trajectory, including quiet dates. The two horizon columns refer to the
same path at the second and third subsequent exchange closes; the output
retains the target date, raw level and reason for each unavailable target.
The producer declares the observable column names explicitly. A replacement
feature set can retain the signal keys and prior beta and supply its own
column list to the same aligner. Individual predictors can still be missing
on an eligible target row. Use the
common sample protocol when comparing models on the same task.

## Reuse the delivery with another generating process

A producer can construct `hedging.simulation.SimulationOutput` from its
observable history, separate truth and a manifest derived from the requested
paths and schedule. The public field names are in
`hedging.simulation.contracts`. Declare the opaque path key, family, fixed
N/O/V/B mechanism, first session, first eligible signal session, last session
and full clock identity for each path. Choose public keys and their order
independently of the label. Truth supplies a row for every session of each
declared life, including an explicit missing value for an unknown beta.

The caller supplies `dgp_id`, `dgp_version`, `generation_id` and
`innovation_group_id` when constructing the output. The DGP name and version identify the law and its specification. The generation identifies this concrete
artifact within that specification. Its producer must change the identity
when inputs, relevant parameters, generator behavior or draws change. The
Gaussian baseline preserves its M2 digest. Its innovation group derives
from the actual seeded family stream. Variants reusing draws from another
producer must carry the original group, even across family or DGP names.

The shared constructor binds the generation and DGP stamps to fresh truth
and to the declared manifest, where the innovation group is also recorded.
`feature_artifact` passes only the history to the feature function and stamps
the result with the same generation and a separate `feature_spec_id`. It
rejects a conflicting source. Preserve each producer's own frame attributes
or a versioned sidecar when saving and restoring artifacts. The two inputs
are checked independently against the plan. Gaussian settings, calibration
and diagnostics are optional to the protocol. The [hand-written path
fixture](../tests/test_simulation_contracts.py) uses this interface from
reference estimation through verified delivery.

Freeze one `SamplePlan` covering all related experimental variants with a
role for every family and independent `TradingCalendar` instances from the
run specification. Use globally distinct path keys within the plan.
Shared innovation groups must stay in one role. Build a batch on one clock,
generation and signal window. Select a single path by its declared ID and
supply that path's rows from both stamped frames. At delivery, specify the
expected path set and independent inclusive windows. Omitting `path_ids` requests
the full population. Verification reconciles both tables against
the plan's calendar and path lives. Each verified delivery admits one DGP
and version. Different generations and path lengths can contribute separate
batches to that delivery.

The outer caller supplies each model owner only the role it may use. Save
the experiment identity, scenario distribution, source calibration,
feature settings, code revision and selected population beside the plan.
The synthetic run uses the following metadata to link its outputs.

```python
run_metadata = {
    "experiment_id": "guide-gaussian-baseline-v1",
    "dgp_id": family.dgp_id,
    "dgp_version": family.dgp_version,
    "plan_id": plan.plan_id,
    "feature_spec_id": feature_spec,
    "calibration_id": cal.artifact_id,
}
```

The actual settings, inputs and role assignments must remain retrievable
under those identities. The checks rely on producers declaring the shared
innovations and assigning generation identities faithfully. They cannot
detect hidden reuse across independently assembled plans. Real inference
takes only observable features and fitted artifacts. See the
[model handoff](model-handoff.md).
