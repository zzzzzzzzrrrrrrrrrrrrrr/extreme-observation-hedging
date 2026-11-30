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

from hedging.observations import PairSelection, TradingCalendar, prepare_observations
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
centered moments, slope shrinkage toward one and a refitted intercept. Its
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

## 2. Calibrate the generator from development

```python
from hedging.calibration import CalibrationPeriod, CalibrationSettings, calibrate_simulator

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
from hedging.simulation import SimulationSettings, simulate_family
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
plan = SamplePlan(pd.concat([f.path_manifest for f in families.values()]),
                  family_splits=roles)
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

The frozen plan is built from planned family assignments and independent
generation manifests. Each row records the opaque path key, family, mechanism,
generation version, clock identity, first session, first signal session and
last session. Alternative generators supply the same declarations. The truth
table covers each path's declared life, including explicit rows for unknown
beta. Sources with different clocks, generations or signal windows use
separate calls. A single-path investigation selects its declared ID, takes
that path's rows from each stamped frame, and passes the same subset to both
checks. Omitting `path_ids` requests the full planned population.

The trusted feature producer runs on the supplied history. At creation the
training boundary stamps its frame and the truth frame with
`attrs["generation_id"]`. If storing frames separately, preserve and restore
each producer's stamp with its own artifact. A format that drops metadata
requires a separately saved sidecar. Never restamp a loaded result from the
other input. The join checks both stamps and the clock against the plan.
Assign a new feature specification ID when the reference, selections, feature settings or producer version change. Verification checks that identity and the declared columns. It reconciles disjoint batches to the expected paths and protocol
windows, including different per-path windows supplied as a mapping. The
returned model feature table has no generation metadata.

The orchestrator keeps the whole plan and chooses which batches each role can
read. Keep the calibration/input versions, reference and feature settings,
scenario, seeds, code revision and protocol windows with reusable artifacts.
These local checks assume trusted producers and intact storage. Real inference
stops at the ordinary observable features. See the [model handoff](model-handoff.md)
for downstream inputs and synthetic acceptance examples.
