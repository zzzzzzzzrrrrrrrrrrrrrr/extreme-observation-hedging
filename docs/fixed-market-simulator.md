# Fixed-market stock simulator

The fixed-market method runs the frozen final Step 7 law through the shared
`FamilyRequest` / `SimulationOutput` interface. The team can use the Gaussian
method separately for the original baseline. Import the new method from
`hedging.simulation.methods.fixed_market`.

## Build the private inputs

From the repository root, use the project environment and the authorized
`cohort_2005_ciz/study` extract documented in [data access](data-access.md).
The command needs the study manifest, the original cohort, `daily/2006.parquet`
through `daily/2009.parquet` (including SPY), and the corresponding decimal
daily RF rows in `factors.parquet`.

```sh
uv run --locked --no-sync python scripts/calibrate_fixed_market.py
```

The command estimates EW shrinkage and stock anchors on the training sample,
fits the fixed-market background, then calibrates O, V and persistent B against
seeded constant-beta paths. It reloads the six fitted files and verifies a
paired N/O/V/B family before publishing the bundle under
`reports/fixed-market-calibration/`. Use `--study` for an existing extract
elsewhere and `--output` for a fresh private directory on repeat runs.
The manifest records source identities and the digest of this build. Keep a
trusted copy of that digest with the experiment that consumes it.

```python
import json
from pathlib import Path
from hedging.simulation.methods.fixed_market import load_frozen_law

bundle = Path("reports/fixed-market-calibration")
manifest = json.loads((bundle / "manifest.json").read_text())
private_input_paths = {key: bundle / name for key, name in manifest["files"].items()}
law = load_frozen_law(expected_sha256=manifest["law"], **private_input_paths)
```

## Replay an archived fit

To replay the historical audit using the original six artifacts, use the
original audit-open digest. Rebuilding writes fresh provenance, so the
historical and rebuilt manifests can have different byte-level identities. The loader checks the final fit against that digest, then verifies the background fit, previous V fit and all three mark tables against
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
from hedging.simulation.methods.fixed_market import FixedMarketFamily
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
