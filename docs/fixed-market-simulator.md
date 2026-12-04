# Fixed-market stock simulator

The fixed-market method runs the frozen final Step 7 law through the shared
`FamilyRequest` / `SimulationOutput` interface. The team can use the Gaussian
method separately for the original baseline. Import the new method from
`hedging.simulation.methods.fixed_market`.

## Private inputs

Load the final freeze locally. The loader verifies the final fit against the
trusted digest recorded as `law` in the original audit-open manifest. It then
verifies the background fit, previous V fit and all three mark tables against
the component hashes in that freeze. The signed persistent B marks must equal
the raw empirical marks times the robust gain. The old count-corrected amplitude
and the short B subtype do not enter the final draw.

| Argument | Local artifact |
| --- | --- |
| `final_fit` | Final net-rate / robust-amplitude `intervention-fit.json` |
| `background_fit` | Frozen fixed-market risk `fit.json` |
| `v2_fit` | Shock-v2 `intervention-fit.json`, including the pre-thinning arrival rates |
| `o_marks`, `episode_marks` | Original `training-o.parquet` and `training-episodes.parquet` |
| `v_marks` | Shock-v2 `training-V-marks.parquet` |

## Paired paths for Step 8

Supply an ordered, contiguous market-session window of realized SPY excess
returns, its preceding market history, and a base beta and residual scale from
the same eligible training stock/date anchor. The onset is a zero-based
position in the supplied window. The development hedge experiment uses 252
pre-onset sessions and includes all required post-onset scoring sessions.

```python
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.fixed_market import FixedMarketFamily, load_frozen_law

law = load_frozen_law(expected_sha256=freeze["law"], **private_input_paths)
generate = FixedMarketFamily(
    law, spy_window, base_beta, residual_scale, onset,
    previous_session=preceding_spy.index[-1],
    preceding_market=tuple(preceding_spy.tail(20)),
)
request = FamilyRequest(family_id, seed, private_path_tokens)
family, = run_monte_carlo(generate, [request])
```

Draw the calendar and stock anchor before looking at the future path. If a
background jump hits the proposed onset, the generator raises `OnsetCollision`.
Count the entire candidate as excluded for every sibling. Passing the same
seed, family ID and tokens keeps innovations paired across mechanism subsets
and V stress scenarios. Set `v_stress` to 1.5 or 2.0 for the declared peak SD
stress. The empirical V envelope is the default. Only the stock history and
realized market belong in predictors. Onset, true beta and mechanism identity
belong in scoring. The supplied wrapper stamps each new family; replaying an
archived notebook seed also requires its original calendar, anchor and stream
allocation.

## Natural-frequency mixture

`market_state` builds lagged market spillover and scales today's market return.
`FixedDesignBackground.draw_with_flags(rng)` supplies a `BackgroundPath` and
the collision flags from the same stock draw. Multiply its stock innovations
by the training anchor's residual scale. Call
`law.mixture(x, epsilon, base_beta, background_jumps, arrival_rng, rf)` with
the separate mixture clock. The returned stock excess returns include the
smooth physical floor; the accompanying `MechanismPath` records latent beta,
onsets, additive impulses and residual multipliers. The mixture uses net
arrival rates; balanced families deliberately supply O even with a zero
incremental O rate. Keep private fits, paths, and output reports in local
storage.
