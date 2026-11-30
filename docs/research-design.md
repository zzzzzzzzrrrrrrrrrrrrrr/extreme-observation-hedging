# When should an extreme observation change a stock–SPY hedge?

Working research specification, November 28, 2026. This document synchronizes
the current research pipeline; it does not report a completed experiment.
The cohort and coverage facts below come from the existing data audit. The
simulation-trained models and final execution ledger remain to be implemented
and validated. Numerical windows, priors, costs, position limits and other
candidate settings must not be mistaken for established empirical facts.

## Research question and scope

After an extreme stock return, when should its SPY hedge change, by how much,
and what are the losses from reacting too much or too late? Each experiment
holds one stock at a specified notional and changes its SPY hedge. The 500
stocks supply separate hedging problems, not portfolio weights to optimize.
The project does not propose an expected-return signal or promise alpha.

The first stage uses **state probabilities and conditional beta means**:

1. Use real formation data to fix the cohort, and real development data to
   estimate plausible simulation parameters and define causal features.
2. Generate simulated return histories with known generating mechanisms and
   beta paths; keep observable inputs separate from supervision labels.
3. Train a shared mechanism classifier and mechanism-specific beta predictors.
4. Apply those fitted functions to real histories, form a hedge target, and
   decide whether and how much to trade under the execution rules.
5. Compare models and trading rules on validation data, freeze the plan, and
   evaluate independent simulations and chronological real holdout data.

Full beta and return distributions remain a later research goal. Four state
probabilities plus conditional means do not constitute a full beta posterior.
The first stage is a future benchmark for beta-mean forecasts and hedge results,
not for distribution calibration. Under the same squared-loss assumptions,
identical conditional means imply identical targets; a richer distribution
alone does not guarantee different trades.

## Stocks and observable data

Each position holds one of the existing **500 stocks**. **SPY**, CRSP PERMNO
84398, is the common hedge instrument. A hedge ratio of 0.8 means shorting
$0.80 of SPY per dollar of stock. Negative hedge ratios correspond to long SPY.

The formation date is December 30, 2005. The existing CRSP snapshot contained
4,757 US-incorporated ordinary common shares meeting the formation-day trading
and capitalization conditions. The historical-return and positive-volume
checks left 4,251 eligible securities. Sort by formation-date capitalization,
breaking ties by PERMNO, into five nearly equal-count strata of 851, 850, 850,
850 and 850 securities. Retain the existing draw of 100 per stratum, seed 2005;
do not draw again. S&P 500 membership is not an exclusion criterion.

The saved sample contains 500 distinct issuers covering 56 two-digit SIC groups.
The audited follow-up has 5,031 sessions in 2006–2025, with 185 original members
observed on the last session. These are coverage findings, not strategy results.
Use PERMNO through ticker changes and do not replace exits. Primary conclusions
concern this formation-date cohort on evaluable dates, not all stocks listed in
2025. See the [coverage audit](../notebooks/cohort-coverage.qmd).

The membership file is `data/cohort_2005_ciz/cohort.parquet`; the companion
`selected_stocks_2005.csv` records identifiers, capitalization groups and SIC.
Audit formation-period industry and stock–SPY correlation coverage, and freeze
subgroups before final evaluation. They are evaluation groups, not additional
sampling strata. Retain missing or insufficient-history categories rather than
retrospectively replacing stocks. A separate descriptive formation regression
or correlation is not the unobserved daily true beta.

Use provider-defined **simple total returns**, in decimal units, for the stock
and SPY over matching intervals. In the current CIZ extract the return field is
`dlyret`. Verify risk-free-return units and dates, then define

$$
y_{i,t}=r_{i,t}-r^f_t,\qquad x_t=r^{SPY}_t-r^f_t,
\qquad y_{i,t}=\alpha_i+\beta_{i,t}x_t+\epsilon_{i,t}.
$$

This is a candidate market model with a tradable proxy, not a CAPM test.
Check identifiers, duplicate dates, return durations, missingness, corporate
actions and terminal records using the provider's definitions. A multi-session
return must not be paired with one day's SPY return. Do not replace missing
returns with zero, remove valid extreme declines, or adjust dividends and splits
again when the supplied return already includes them.

Keep estimation eligibility, trading eligibility and P&L valuation availability
separate. A terminal return can belong in P&L even when a new trade is prohibited;
an unknown terminal value is not zero loss. Actual-share execution additionally
requires prices, split adjustments, cash dividends and exit information. The
existing return panel alone does not establish availability of those fields.

## Data splits and information time

The following years are the current **proposed** split, to be recorded before
model selection; they are not estimated optimal boundaries.

| Real-data period | Use |
| --- | --- |
| Formation/initialization: 2005 and required earlier history | Fix the cohort and formation groups; initialize historical statistics |
| Development: 2006–2014 | Estimate simulator ranges, define features and benchmarks; later establish trading-band candidates |
| Validation: 2015–2019 | Compare a limited set of model, prior and trading-rule candidates |
| Final evaluation: 2020–2025 | Evaluate frozen methods; no outcome-driven tuning |

Formation data are not labeled state-training data. Real returns contain no
known N/O/V/B or true-beta labels. Simulations have their own independent
**training, tuning, probability-calibration and final-evaluation groups**.
Keep all dates and mechanism variants of the same underlying market/noise-path
family in one group; random neighboring-window splits would leak information.

Exclude future supervision targets and event windows crossing a split boundary;
leave a separation covering the execution delay and longest target interval.
Historical features may use observations already known before the boundary.
Model parameters remain frozen during final evaluation, while reference
statistics, features and positions continue their specified sequential updates.
Record any previous inspection of final-period strategy performance. A period
used to choose a method cannot subsequently be called untouched, including when
a full-distribution version is developed later.

The proposed daily execution convention is:

| Time | Permitted action |
| --- | --- |
| Close of t | Observe returns; form features and an instruction containing the hedge target and selected band |
| Close of t+1 | Evaluate that instruction against actual holdings and prices; trade if required and eligible, without refreshing its forecast |
| Close of t+2 | Observe the first complete return interval after that execution opportunity |

This close-price convention is an idealized backtest assumption requiring cost
and execution sensitivity checks. It is not proof that such closing execution
is feasible. Changing execution time requires corresponding market data,
forecast targets and accounting changes.

## Reference estimation, features and simulator calibration

Use a common causal reference regression with an intercept. The current
candidate is exponentially weighted estimation with shrinkage toward beta 1;
window and shrinkage choices remain to be selected. The existing early EW code
has no shrinkage and is not automatically this final benchmark.

For today's observation, calculate

$$
e_{i,t}=y_{i,t}-\hat\alpha_{i,t-1}-\hat\beta^{ref}_{i,t-1}x_t,
\quad u_{i,t}=e_{i,t}/\hat\sigma_{\epsilon,i,t-1},
\quad E_{i,t}=\mathbf{1}\{|u_{i,t}|>c\}.
$$

The reference coefficients and residual scale for this diagnostic use information
through t−1. Fix the event threshold and initialization rules before final testing.
Use the same event set for every method; the models and full strategy operate
daily, not only on flagged dates.

Construct the same feature vector Z from real and simulated observable histories.
Candidate inputs include the prior reference beta and its uncertainty, current
standardized residual and market return, past residual persistence, joint
market–residual movements, market variation, and fast-minus-slow beta estimates.
Fit transformations on the designated training/development data. Do not include
simulated true beta, shock times, future persistence or future returns in Z.
Update the reference regression after extracting the current features so today's
observation is not already absorbed into the prior beta.

Real development data supply a common SPY daily standard deviation and a table
of paired reference-beta and residual-standard-deviation estimates from the same
stock and date. The candidate procedure retains month-end records, using the
preceding 252 sessions and at least 200 valid sequential prediction errors for
the residual estimate; these window numbers remain proposed settings. Count
insufficient records, do not fill them with zero. Estimate one common market
standard deviation from development-period SPY returns, counting each date
once rather than once per stock. Hold it fixed in baseline simulations.

Sample stocks uniformly among those with usable records, then a usable month-end
within the selected stock, retaining its beta and residual estimate together.
Use the same base-parameter sampling rule across mechanisms. Compare the ordinary
residual standard deviation with a robust MAD-based sensitivity estimate, without
removing observed crashes. Estimated residual variability can include beta error
and omitted effects; it is not known true idiosyncratic volatility.

Historical extremes constrain plausibility but do not identify latent mechanism
frequencies, true jump sizes or durations. Keep those scenario assumptions
explicit. Compare simulation features, tails, volatility persistence and event
rates with development data before training a final candidate specification.

## Known mechanisms and simulation labels

The baseline generator is

$$
y_t=\beta_t x_t+\epsilon_t,\qquad
x_t=\sigma_M z^M_t,\qquad
\epsilon_t=\sigma_\epsilon a_t z^\epsilon_t+o_t.
$$

The main simulation sets the intercept to zero and uses zero-mean innovations,
a common fixed market variance, iid Gaussian market returns, and conditionally
independent market, residual and beta innovations. These assumptions support
the beta-mean hedge derivation below; they are not claims about real markets.

| Label | Generating mechanism | What varies |
| --- | --- | --- |
| N | Normal background | Constant beta; ordinary residual noise can still generate extremes |
| O | Temporary stock-specific shock | Constant beta; sparse additional residual shocks lasting one or a few days |
| V | Residual-volatility episode | Constant beta; residual variability rises for a period, then returns |
| B | Beta change | Beta jumps with varying magnitudes and persistence/decay; baseline residual noise |

S identifies the mechanism generating a simulated path segment, including its
warm-up, and remains fixed within each main-generator path. It is not a label
that a specific shock occurred today. Quiet dates in
a B path still have label B. Model probabilities are not confirmed real-event
causes or an exact recursive Bayesian posterior for the same historical event.
Gaussian noise is an innovation distribution, not a separate state.

A candidate beta-change process uses

$$
\beta_t=b+\delta_t,\quad \delta_t=\rho\delta_{t-1}+I_t\Delta_t,
\qquad \rho=2^{-1/H_{1/2}}.
$$

Shock arrival rates, magnitudes, durations, half-lives, warm-up and path lengths
remain scenario parameters to assess on development/validation data. Distinguish
mechanism mixture probabilities from within-mechanism shock arrival rates.
Do not present an equal simulation allocation as an estimated market frequency.

Generate observable x,y histories and store true S, beta paths and shock records
separately. Features must not reset using knowledge of a simulated shock.
Provide future beta at two and three trading days as supervision. Check simulated
simple returns for impossible values below −100%; do not silently clip them and
claim the original model still holds.

Reserve heavy tails, stochastic market volatility, nonzero drift, correlated
innovations, parameter extrapolation, simultaneous mechanisms and switching for
explicit stress tests. A changed generator does not automatically preserve the
baseline hedge formula. Out-of-range fallback rules must be chosen and frozen
before final evaluation, not improvised after seeing test losses.

### Experiments across generating processes

The main experiment trains the classifier, conditional beta models and direct
benchmark under one Gaussian data-generating process (DGP) protocol. Record
the experiment identity, DGP specification and scenario distribution, mechanism
definitions, family splits, task-specific eligible populations, weights and
evaluation conditions. The experiment can span many generation identities.
Batches drawn from the same artifact retain its identity. Paths that share innovations or a sampled
underlying trajectory belong to one role across all related variants.

An **alternative-DGP experiment** requires a specified law and population.
Refit, tune and calibrate the compared components under that protocol and
evaluate on independent families. In a **cross-DGP stress test** the fitted
models, transformations and probability calibration are frozen before scoring
in the alternative environment. Report its results separately. Recheck any
conditional-moment assumptions needed to interpret beta as a hedge target.

A **mixed-DGP training experiment** would first need an explicit common mixture
population, environment weights, compatible state semantics, effective priors
and independent evaluation. Combining a classifier from one law with beta
experts from another is a **separate transfer hypothesis**. The conditional
expectation decomposition uses state probabilities and within-state beta means
for the same population and conditioning information. A shared schema or a
matching class prior alone cannot establish that condition. The existing
[prior protocol](#effective-priors-and-probability-adjustment) applies to each
experiment. Switching, overlapping or new states also require a new label
protocol before using path-level supervision.

## Simulation-trained models

| Component | Observable input | Simulation supervision | Output |
| --- | --- | --- | --- |
| A: shared classifier | Z at the decision close | Generating mechanism S | Four probabilities for N/O/V/B |
| B: conditional beta experts | The same Z, including prior reference beta | Future true beta minus prior reference beta | Conditional beta means for each mechanism and forecast horizon |

Regularized multinomial logistic regression is the initial classifier candidate;
ridge regression with a limited, specified set of transformations is the initial
expert candidate. Algorithms and tuning choices are not yet final empirical
findings. Comparing candidate classifiers belongs to component A; stacking is
not a requirement of the current pipeline.

Use simulation tuning groups for model selection and the separate calibration
group for probability reliability and, if needed, a temperature parameter.
Check log loss, Brier score and reliability on all dates and flagged dates.
Simulation calibration does not establish real-world calibration.

For horizon l in {2,3}, fit beta corrections and form

$$
m_{s,l}(Z_t)=\hat\beta^{ref}_{t-1}+g_{s,l}(Z_t),
\qquad d_{t,l}=\beta^{true}_{t+l}-\hat\beta^{ref}_{t-1}.
$$

Four two-day experts forecast beta for the full strategy's first post-execution
return, t+2. Four additional three-day experts support the event diagnostic's
pre-event forecast for that same target date. There is one classifier with
horizon-specific experts, not eight classifiers. Parameters are shared across
stocks, while each input retains its stock's history and current beta estimate.

### Effective priors and probability adjustment

Measure the training and calibration priors separately on their admitted
classifier windows. For either group $G$, with nonnegative effective window
weights $a_i$ and positive total weight, its prior for class $s$ is

$$
\pi_{G,s}=\frac{\sum_{i\in G:S_i=s}a_i}{\sum_{i\in G}a_i}.
$$

Sampling determines which windows enter each sum. In training, include the
classifier loss weights. For calibration, use the weights defining the
population represented by the published probabilities. Reporting a separate
reliability diagnostic on flagged dates leaves that source prior unchanged.
The target prior is a prespecified candidate distribution for the application.

The first stage uses independent training and calibration families with
matching effective class priors. Verify adequate support for N, O, V and B
in both groups. Align the calibration population by explicit sampling or by
multiplying each admitted window's base weight by
`pi_train[s] / pi_cal,base[s]`, where the denominator is the class mass
under the base calibration weights before alignment. Recompute the effective
calibration prior, check it against the training prior and retain both measured
vectors and their weighting protocols. Insufficient support or a mismatch
precludes accepting the fit under this protocol. Class-only reweighting
preserves the base calibration distribution within each class. Selection or
weighting that varies within a class requires a separate transfer check.

Write $U$ for the information used by the probability calibrator, such as
the classifier score vector. If its output estimates the source posterior
$q_{\mathrm{cal},s}(U) = P_{\mathrm{cal}}(S=s \mid U)$, the label-shift adjustment is

$$
p_s(U)=\frac{q_{\mathrm{cal},s}(U)\,\pi_{\mathrm{target},s}/\pi_{\mathrm{cal},s}}
{\sum_{k:\pi_{\mathrm{cal},k}>0}q_{\mathrm{cal},k}(U)\,\pi_{\mathrm{target},k}/\pi_{\mathrm{cal},k}}
\qquad (\pi_{\mathrm{cal},s}>0).
$$

Use the actual source prior recorded with the calibrated probabilities. Reject
a target with positive mass outside that source support. A class absent from
both populations contributes zero, and a zero normalizing mass makes the
prediction unavailable. The adjustment assumes the distribution of $U$ given
each class transfers from source to target. With a score-only calibrator it
estimates a score-conditional probability. Using it as $p_s(Z)$ in the
feature-conditional mixture additionally requires the score to retain the
class information in $Z$. Transferring the beta mixture also requires the
within-class conditional beta means to transfer. Matching class proportions
alone establishes none of these assumptions. Validation hedge loss can select
a candidate prior but cannot identify true market frequencies.

## From predictions to a hedge target

Apply the fitted functions to real Z, without supplying a real state label or
simulating a new path identical to the observation. Combine predictions as

$$
f(t+2\mid t)=\sum_s p_s(Z_t)m_{s,2}(Z_t).
$$

This is model averaging of conditional means under the simulated model and
candidate prior. Both probability and predicted beta matter: a high probability
of B need not imply a large trade if its beta change will have decayed by execution.

For next-period stock and SPY excess returns Y and X, the unconstrained
minimum-squared-error hedge is

$$
h^*(Z)=\frac{E[XY\mid Z]}{E[X^2\mid Z]},\qquad E[X^2\mid Z]>0.
$$

Using the beta mean directly requires Y=beta X+epsilon,
E[X epsilon | Z,S]=0, a common market second moment across mechanisms, and
E[beta X² | Z,S]=E[beta | Z,S]E[X² | Z,S]. The fixed-common-variance baseline
satisfies these conditions; learned predictions remain approximations. Real
markets and stochastic-volatility stress scenarios need not satisfy them.

The first-stage target is therefore `clip(f(t+2|t))` under those stated
assumptions, with the same finite position limits for all methods. Select and
record limits during development/validation. This replaces a manual choice
among no, half or full adjustment with a continuous forecast-derived target.

If these conditions fail, predicting mechanism-specific E[XY|Z,S] and E[X²|Z,S]
and taking the ratio of their probability-weighted sums is a possible later
extension, not a silent substitution for this stage. MSE hedging must not be
called minimum-variance hedging without the required conditional-mean assumptions.

## Automatic trading and accounting

The target alone is not a trade. With fixed stock notional N, a short-positive
SPY share count qminus and execution price P, calculate the actual pre-trade ratio
`hminus = qminus * P / N`, after split adjustment. The instruction formed at t
contains the target and a previously selected band delta_h. At t+1, ordinary
rebalancing follows

$$
d=h^{target}_t-h^{-},\qquad
h^{new}=\begin{cases}h^{-},&|d|\le\delta_h,\\
h^{target}_t,&|d|>\delta_h,\end{cases}
\qquad \Delta q=\frac{N(h^{new}-h^{-})}{P}.
$$

The band is measured in SPY dollars per dollar of stock, not state probability.
Outside it, trade to the target, not only to the band boundary. Retain delta_h=0
as the target-following control. A positive trade adds SPY short exposure under
this sign convention. The band is a testable rule, not a derived cost-optimal
policy or proof that a trade's benefit exceeds its cost.

When tradable, restore the stock leg to N at each close under common rules.
Inside the SPY band, retain actual SPY shares and their price drift; do not score
an unexecuted target. Initialization, liquidation and enforcement of common hard
SPY position limits override ordinary band inaction when trading is permitted.
A limit breach trades to the clipped target, not a separately invented boundary
policy. If either leg cannot trade, postpone rebalancing of the pair, retain
positions and cancel the unexecuted instruction. On resumption, use only an
eligible instruction from the preceding trading day, not a queue of stale orders.

With the stock leg restored to N, hedged excess return is g=y−hx using actual
holdings. If the stock leg could not be restored, use g=a y−b x, where a and b
are beginning-of-period exposures divided by N and b is short-positive. Mark
unreliable valuations and terminal losses as unknown rather than zero.

A full ledger records shares, prices, cash dividends, corporate actions, financing,
stock and SPY trades, entry and exit. Dividend-inclusive total-return growth is
not the share-price change for calculating orders, and dividends must not be
counted twice in P&L. SPY turnover is N|hnew−hminus|; stock-leg rebalancing also
incurs costs. Report gross MSE, turnover, trading costs in basis points,
borrow/financing charges and after-cost P&L separately. Do not subtract a
basis-point cost directly from squared-return MSE and call it net MSE.

Audit execution data before claiming an actual-share backtest. If only the
existing returns can be used, label the initial experiment as an idealized
return backtest with a turnover proxy. It does not validate share-level
transaction costs. No market downloads or executions follow merely from this
research specification.

## Development, validation and freezing

Only after models, targets and ledger rules are ready, replay delta_h=0 on
**real development data** to observe target-minus-actual-position differences.
Combine those differences with tradability and justified spread, fee and
slippage assumptions to propose band ranges. This is candidate construction,
not independent out-of-sample evidence. No fixed positive-band grid or 1%
risk-increase allowance is specified.

Run each candidate on **real validation data**, with its own complete holdings
path. Removing small orders from a zero-band trade log is not equivalent to
replaying a positive band. Compare common-stock/date risk, turnover, costs and
uncertainty. A positive band is one parameter per method across stocks, not an
ex post stock-by-stock selection.

Select a trading rule only under an explicit risk budget, cost objective or
other stated tradeoff. Minimum MSE alone does not choose the acceptable
risk–cost tradeoff. Without such a preference, freeze and report a prespecified
set of candidates without claiming a unique optimum. Keep the candidate set
limited, state tie-breaks and record validation-driven revisions.

Freeze cohort/weights, data definitions and splits, features and reference rules,
simulator and priors, trained models/calibration, benchmarks, position limits,
bands and selection criteria, execution/cost/fallback rules, event definitions,
metrics and inference settings before final tests. Simulator statistics still
come from development data if validation guides a revision. Final outcomes do
not feed back into tuning. A negative validation result is not a reason to
withhold a correctly specified final comparison.

## Benchmarks and final evaluation

Use the same eligible stocks, dates, information, limits, execution and cost
rules. The comparison set includes:

- Exponentially weighted regression with shrinkage and rolling OLS.
- A robust regression/update candidate; robust weighting does not mean removing
  extreme observations from the input panel.
- A slow-update control matched to the selected state method's validation
  turnover under delta_h=0, then frozen. Test and positive-band turnover must be
  reported separately; they are not automatically matched.
- Direct simulation-trained beta regression with the same features, simulated
  paths and two/three-day target horizons, without explicit state probabilities.
- The first-stage state-probability/conditional-mean method.

For each horizon $l$ in {2, 3}, measure `pi_train,l` on the direct head's
eligible training windows with their base weights, before adjustment to the
target prior. Multiply each base weight by `pi_target[S] / pi_train,l[S]`.
Require support at that horizon for each class with positive target mass.
Normalize squared loss by the sum of the resulting weights before adding the
regularization penalty. Horizon eligibility can change the class mix even
when the classifier's training and calibration priors agree.

For paired simulation tuning or evaluation, measure the base prior on the
common eligible comparison windows for that role and horizon. Apply the same
target-to-base multipliers to both methods. Each comparison requires support
for every positive target mass. Real evaluation uses common stock/date
weights, never unknown real states. If the state model beats only a
linear direct regressor, also check a direct nonlinear candidate with comparable
capacity and tuning effort before attributing improvement to state structure.

### Known-truth simulation evidence

On independent final simulations, examine classification probabilities, beta
errors, revisions and hedge loss. Report all-day and event behavior, plus unseen
mechanism/parameter stress tests. Good in-generator calibration cannot prove
real calibration. A simulation oracle may know current latent variables and
parameters, but not future innovations; an ex post optimum is a hindsight bound.
A trade in O is not automatically wrong, because the pre-event hedge may already
have been misestimated.

### Experiment A: common-start revision diagnostic

Use common events E and common old hedge `h0 = clip(beta_ref[t-1])`. Compare
forecasts for the **same future date**, t+2:

$$
f_{post}=\sum_s p_s(Z_t)m_{s,2}(Z_t),\qquad
f_{pre}=\sum_s p_s(Z_{t-1})m_{s,3}(Z_{t-1}),
\qquad h_{e,m}=\operatorname{clip}(h_0+f_{post,m}-f_{pre,m}).
$$

Compute the untruncated forecast difference before applying common bounds.
The prior forecast's three-day horizon is necessary because its feature date
is t−1. This diagnostic anchors the action at h0; it is distinct from each
method's original complete-strategy target and internal estimator state.

The proposed diagnostic uses delta_h=0 and H in {1,5}, scoring returns ending
at t+2 through t+1+H with a fixed hedge coefficient. Compare its mean squared
hedged return with retaining h0 on the same outcomes. The five-day fixed-
coefficient score is not automatically fixed-share executable P&L or a strategy
net return charging only an initial trade. The current proposed event cooldown
excludes t+1 through t+6 after accepting t, so the next accepted event is no
earlier than t+7; the complete strategy still operates daily.

Window refresh and separate horizon fits also affect the revision. Do not claim
to isolate the causal contribution of one new return. Check two/three-day forecast
errors and ordinary-date revisions in simulations, including beta decay on those
dates. Report missing, suspended and terminal events excluded from scoring.

### Experiment B: full sequential strategy

Starting from common initialization, let each frozen method and band maintain
its own predictions, orders and actual positions. Apply the one-day execution
lag and score actual exposure, including no-trade decisions and price drift.

The primary risk metric averages g² across stocks jointly evaluable **within
each calendar date**, then across dates. Compare paired stock/date losses and
report `1 - MSE_hedged / MSE_unhedged`. The unhedged denominator uses the same
stock leg, tradability, actual exposure and dates; it gets no extra rebalancing
opportunities. This metric is not the variance of an aggregated stock portfolio.
Also report single-stock variance, mean return, tail losses, turnover and costs.

Equal-weight primary results describe the selected cohort. If auxiliary pool
estimates are reported, use the formation inclusion probabilities 100/N_k to
weight stocks by inverse inclusion probability, normalized within date, and
label them separately. Such weights do not repair unknown exit losses.

Use synchronized blocks of calendar dates for uncertainty so common shocks and
serial dependence are retained. Choose block lengths from development dependence
and report sensitivity. These intervals condition on the selected cohort;
sampling-aware pool inference requires a separately specified design. Report
prespecified size/industry/correlation subgroups and sample counts without
selecting stock-specific winners after seeing final results. Entirely unseen-
stock generalization would require an additional issuer holdout.

## Evidence that would change the approach

| Finding | Consequence |
| --- | --- |
| Mechanisms remain indistinguishable in well-sampled simulations | Reassess features and identifiability; more simulated rows alone are not a solution |
| Classification is good but conditional beta forecasts are poor | Diagnose magnitude and persistence predictions before claiming useful state decisions |
| No improvement over direct beta regression | No evidence of incremental value from explicit state decomposition |
| No improvement over slow updating at comparable validation turnover | Gains may reflect update speed; inspect actual test turnover and narrow attribution |
| Simulation gains do not transfer to real holdout | Report transfer failure; examine simulator coverage, priors and execution assumptions |
| Market second moments differ by mechanism or residuals correlate with the market | The beta-mean action interface may be inadequate; any moment-based extension is a separately stated change |
| Changes dissipate before execution, or costs consume the gains | Daily delayed hedging may have no usable benefit under those conditions |

Development or validation findings may motivate documented revisions. Findings
first seen in final testing are results of the current version, not permission
to retune and reuse that period as untouched evidence. Report unfavorable and
uncertain findings as well as favorable ones.

## Implementation handoff

Keep the research question, fixed cohort, simulation-training role, first-stage
mean interface and validation-based band procedure unchanged during the initial
implementation. Algorithms, exact windows, scenario ranges, priors, position
limits, cost assumptions and the final selection objective still require explicit
configuration and validation; do not inherit old code defaults silently.

The early `baseline.py` and `pilot.py` implement a return-based hold-versus-full-EW-
update diagnostic and strategy comparison. The old planning draft's no/half/full
choice is not the main policy specified here; half adjustment is not implemented
in those files. Their turnover proxy is not the required final actual-position ledger.
Reusable data and reference routines must be checked against these definitions.
The [software architecture](architecture.md) records module boundaries, public
contracts and verification. The [model handoff](model-handoff.md) supplies
synthetic examples for independent implementation.
