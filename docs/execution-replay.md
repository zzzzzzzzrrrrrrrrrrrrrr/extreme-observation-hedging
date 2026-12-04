# Hedge decisions, replay and evaluation

The [synthetic notebook](../notebooks/synthetic-replay.ipynb) is the executable
entry point. It creates separate artificial initialization and replay tapes,
fits candidate models on designated simulation families, and replays independent
accounts. It also demonstrates a new causal feature and an independently fitted
classifier through the same public contracts. Open it in Jupyter and run all
cells with the project kernel; optional rendering commands are in the
[README](../README.md#research-notebooks). Its code cells are part of the standard
pytest suite. No licensed inputs are needed.

## Start at a handoff

| Available input | Public call | Return and next owner |
| --- | --- | --- |
| Reference result and an independent forecast calendar | `hedging.models.methods.reference_forecast.reference_forecasts` | Unclipped levels at two and three sessions. Provenance identifies the observation source, market instrument, reference specification and carry-forward rule. Use `signal_keys` to request only selected signal closes after initialization. |
| Fitted direct model or target-adjusted probabilities and conditional levels | `direct.predict(signals)` or `hedging.models.combination.combine_forecasts` | The same forecast keys and units. Fitted provenance retains its training population. `Forecasts.evaluation_rows()` carries observable source stamps through concatenation. |
| Forecasts for A | `hedging.strategy.revision_targets(forecasts, limits=...)` | Pre/post forecasts for one target, common clipped pre-event hedge, revised ratio and availability. Event selection and fixed-window losses consume these records. |
| Forecasts for B | `hedging.strategy.hedge_instructions(forecasts, strategy_id=..., hedge_id=..., band=..., limits=...)` | A target ratio valid at one close, with the numerical bounds used by the decision. Replay checks them against its policy. An unavailable prediction remains an explicit row. Optional `fallback=` supplies a separately named, clock/source-matched forecast and records which method supplied the target. |
| Dated instructions and executable market records | `hedging.strategy.replay_shares` | One stock, method and band per call. Per-close rows include actual exposures, orders, fills, cash, claims, gross excess return, financing, turnover, fees, net P&L and valuation status. |
| Only dated excess returns and eligibility | `hedging.strategy.replay_returns` | A fixed-coefficient return approximation and a dollar hedge-turnover proxy. It holds the last executable coefficient between opportunities. Fill prices, share drift, fees and cash P&L are unavailable. |
| Observation schedule and per-method outputs | `hedging.evaluation` | Expected keys, a coverage audit, paired loss tables, separate accounting totals and resampling intervals. A notebook can reuse these results without refitting a model or replaying an account. |

For a standalone strategy, pass precomputed signals and market facts explicitly. The observation version can differ from the market-price version. Supply `observation_source_id` in that case. Use `first_session`, `last_session` and, for a sparse or shorter signal history, an independently declared `expected_signals`. Replay requires every planned instruction, including unavailable ones. A missing row, duplicate key, foreign clock or wrong target is an error.

## Close sequence and account units

On the signal close t, the model publishes a beta level. The strategy clips at the experiment's specified decision point and assigns the effective execution close t+1. Positive hedge shares are **short** SPY. `ReplayPolicy` fixes the stock notional, starting capital and ratio, limits, one-way fees in basis points and exit policy. All amounts in one account use one currency. The example uses fractional shares and full fills at a declared eligible closing price.

At each market close, `Ledger.prepare` applies events to the holdings carried into the interval. A split changes units, an ex-date distribution establishes an entitlement on those units, and a later payment moves the entitlement into cash. Outstanding distributions and terminal claims stay with their original owner after shares are sold. Cash interest and short borrow fees use prior funded balances and the supplied interval rates. The first capital deposit occurs at the opening close.

`execute_close` reads the immutable, market-bound snapshot. With both legs executable it restores the stock notional and compares the target with the dollar ratio of the **actual** hedge shares. The inclusive band is in SPY dollars per dollar of stock. Inside it the hedge shares drift with price. Initialization, declared liquidation and hard-limit enforcement take precedence. If a tradable limit breach has no valid target, the run requires a prespecified fallback. A suspension expires the ordinary instruction for that close. A persistent exit mandate can still act when the surviving hedge first becomes eligible under the declared rule.

`Ledger.book` validates the originating snapshot, orders and fills, applies actual quantities and charges each cost once. An instruction can produce zero trades. Trade and valuation prices have separate fields. P&L over the just-ended interval uses opening exposures. New closing positions first govern the full interval ending at t+2. The ordinary per-date excess return and matched unhedged return use the same actual opening stock leg. Gross dollar P&L also records any fill-to-mark difference. Net dollar P&L includes signed financing and subtracts fees. A cash account can have a known entry fee on a day with no beginning exposure for a risk score.

**Independent reconciliation.** A $100 account buys 10 shares at $10 and sells 2.5 SPY shares short at $20. Opening fees total $2, leaving equity of $98. The fixture's next close includes a 2-for-1 stock split, $5 stock dividend accrual, $1 SPY dividend obligation and price moves. Gross P&L is $9. Financing is −$0.52 and the stock trade costs $0.10, so net P&L is $8.38 and equity is $106.38. Payment of the already accrued dividends adds no second gain or loss. Final liquidation costs $2.10 and leaves $104.28. A second fixture changes the composition of SPY's total return between price and dividend. Holding P&L agrees while the required hedge trades differ. [Account oracles](../tests/test_execution_ledger.py)

An unknown terminal value stays unknown. A security bought for $100, extinguished into a verified $80 receivable and ultimately settled for $60 incurs a further $20 loss on settlement. With an unknown intermediate mark, individual daily losses can remain unknown even when the full funded-account endpoint change is recoverable. `claim_rf` explicitly selects how pending claims enter exposure financing when the interval RF is nonzero. Without a selected convention, the affected excess-risk score is unavailable. Keep the dollar ledger and its reason codes. When a complete sale determines both opening and closing equity, their difference gives net dollar P&L even if the liquidation-day mark is missing. The split between the holding return and the fill-to-mark difference can still be unknown.

## Experiment and inference protocols

**A. Common-start revision.** Use the common causal `is_extreme` flag from the reference features. `select_events` takes a cooldown length and scope. Under a calendar-wide cooldown all candidates on an accepted date enter together. Under a per-stock cooldown another security can enter the next day. `expected_event_keys` fixes the event/horizon grid before examining forecasts. `score_revisions` verifies that both forecasts refer to t+2, respects the split end, and holds the revised ratio fixed for the scoring window. Choose `by_horizon` or `common_longest` for window admission. `paired_event_losses` reports each horizon, the common hold loss and paired difference. Choose equal-event or equal-date weighting and supply cross-horizon weights only for a prespecified joint score.

**B. Sequential replay.** `expected_sessions` derives keys from the frozen stock list and market clock independently of strategy outputs. Include unavailable and post-exit records according to the planned scope. `evaluate_replays` reconciles every account, reports reasons and rejects unexplained omissions. Primary risk first averages squared excess returns among jointly evaluable stocks on a date, then averages dates. Hedge effectiveness uses the same support and actual stock exposure for the unhedged control. Matched share accounts use the same funding, fees, hard limits and exit conventions, while method targets and bands may differ. Account turnover, costs and financing cover the complete expected schedule, including entry and exit. Missing dollar observations carry through totals. Endpoint changes and counts are available where independent ledger marks support them. Asset-level tails, predefined groups and optional weights have separate outputs. Compare idealized results only with the same capability and label proxy turnover.

For equal-weight replays run one stock at a time, concatenate the
`ReplayEvaluation.daily` tables with their `series_id` and call
`hedging.evaluation.aggregate_account_risk(stock_daily)`. It checks that methods
cover the same paired stock-days and returns daily losses and a method summary.
On each paired stock-day, both MSEs must be finite and nonnegative. The
aggregator computes the loss difference from the two MSEs before pooling.
Use the same call on each prespecified subgroup.

The empirical notebook passes its recorded experiment settings to each stock
worker. The worker includes those settings in the checkpoint fingerprint.
It publishes each completed checkpoint and daily account file atomically.
On resume, a verified checkpoint restores a missing or damaged daily file.
Checkpoints with a missing or incorrect checksum are recomputed for that stock.

The empirical replay builds validation features from the development settings
and checks their version against the fitted model before reading a checkpoint.
The readiness sensitivity borrows unchanged accounts only under the original
account settings, after checking the frozen account and market input digests.
The notebook consumes the support and simulation reruns together when present,
with the original companion pair available for historical reproduction. Both model file digests must match the fit comparison, all
calibration families must retain their forecast statuses, and the recorded
probability, state and direct prediction differences must be zero. The first
archived run recorded the two model digests in its impact manifest. If evidence
is missing or disagrees, the notebook stops before borrowing any account.

`hedging.evaluation.hedge_effectiveness(gross_mse, unhedged_mse)` takes the
paired, aggregated MSE series and returns a fraction. A zero or missing baseline
yields a missing result. Multiply the fraction by 100 for percentage displays.

**Forecast error and uncertainty.** For simulated held-out roles, `TrainingPopulation.evaluation_targets(plan)` publishes expected identity, mechanism, true level, availability, horizon and base weight independently of model predictions. Fitted forecasts retain the training split-plan identity at scoring. For an unfitted baseline, `TrainingPopulation.reference_evaluation_rows(forecast)` verifies the source, clock, keys and observable pre-signal beta on the held-out population before attaching comparison metadata. `evaluate_beta_forecasts` checks target dates and applies a common target-to-base weighting within each horizon. Real stocks supply no latent beta labels. `calendar_block_interval` resamples synchronized contiguous market-date blocks, including unscoreable dates in the calendar, and recomputes the paired statistic. `family_interval` resamples independent simulation innovation groups. Use the draw-specific occurrence label for within-group statistics so repeated groups retain their bootstrap weight. Specify block length, seed, draw count, confidence level and statistic before evaluation. An undefined resample is counted and leaves the interval unavailable.

## Decisions before formal use

The notebook's selections exercise engineering paths. A research protocol must freeze the common start, signal fallback, limits and bands, fees and financing, and block length. A per-stock cooldown preserves unrelated events. A calendar-wide cooldown reduces co-occurrence and changes the event population. Per-horizon admission retains more short-window information. Common-longest admission makes horizon populations comparable at the cost of coverage. Mixing horizon scores changes the estimand and requires declared weights.

At permanent exit, `first_tradable_close` clears the surviving SPY leg as soon as it can trade. `after_settlement` leaves hedge exposure while a claim is pending. These choices can produce different returns even for identical beta forecasts. Publish coverage and unresolved claims. A sensitivity bound on unknown liquidation value requires economic assumptions and its own result label. For real-data provenance, RF units, timestamp and corporate-action requirements see the [acquisition audit](acquisition-audit.md#inputs-for-calibration-and-account-replay).

Replay instructions must declare both `limit_low` and `limit_high`; direct
`Instruction` records carry the same `limits` tuple. Execution checks agreement
with the account policy. Evaluation requires `source_id`, `market_source_id`,
`clock_id`, `hedge_id` and the declared funding, bounds, cost and exit fields on
every result table. Omitting a field from every method does not bypass matching.
