# Fixed-market stock simulator

The fixed-market method runs the frozen final Step 7 law through the shared
`FamilyRequest` / `SimulationOutput` interface. The team can use the Gaussian
method separately for the original baseline. Import the new method from
`hedging.simulation.methods.fixed_market`.

## Run without data

From a checkout with the locked project environment installed, this command
generates artificial market returns and illustrative shock parameters in memory.
It prints a paired N/O/V/B example. The same seed reproduces the same table.

```sh
uv run --locked --no-sync python scripts/demo_fixed_market.py --seed 41
```

## Rebuild the empirical law from the team study

Use the authorized `cohort_2005_ciz/study` extract described in
[data access](data-access.md). Supply the study manifest, the original cohort,
the `daily/` Parquet dataset (including SPY), and dated RF in `factors.parquet`.
The reader selects January 3, 2006 through December 31, 2009 from stock-batch
or annual partitions. An extractor manifest may omit the RF unit. Choose
`--rf-unit decimal` for decimal returns or `--rf-unit percent` for percentage
points, according to the source's metadata. An explicit unit must agree with
any unit recorded in the manifest. For a study with verified decimal RF:

```sh
uv run --locked --no-sync python scripts/calibrate_fixed_market.py --study /path/to/study --rf-unit decimal
```

The command estimates EW shrinkage and stock anchors on the training sample,
fits the fixed-market background, then calibrates O, V and persistent B against
seeded constant-beta paths. It reloads the six fitted files and verifies a
paired N/O/V/B family before publishing the bundle under
`reports/fixed-market-calibration/`. Use `--study` for an existing extract
elsewhere and `--output` for a fresh private directory on repeat runs.
The bundle includes the eligible stock/date anchors and the training SPY
series needed for the example below. Its manifest identifies each contributing
source file and the SHA-256 of its sorted training rows. Files containing
only training rows also receive a whole-file checksum. Keep the manifest
with the experiment. Exact empirical replay requires the same input observations,
membership, RF units and settings. A different study vintage can produce a
different fit or insufficient support for the frozen shock specification.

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
historical and rebuilt manifests can have different byte-level identities.
The loader checks the final fit against that digest, then verifies the
background fit, previous V fit and all three mark tables against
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
import hashlib
import pandas as pd
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.fixed_market import FixedMarketFamily

# Continue from the bundle, manifest and law loaded above.
for name, expected in manifest["design_files"].items():
    with (bundle / name).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
anchors = pd.read_parquet(bundle / "training-anchors.parquet").set_index(["series_id", "session"])
market = pd.read_parquet(bundle / "training-market.parquet").set_index("session").market_excess
recipe = manifest["smoke_family"]
date = pd.Timestamp(recipe["anchor_session"])
anchor = anchors.loc[(recipe["anchor_series_id"], date)]
window = market.loc[recipe["window_start"]:recipe["window_end"]]
generate = FixedMarketFamily(
    law, window, anchor.beta_after, anchor.residual_sd, recipe["onset"],
    previous_session=date, preceding_market=tuple(market.loc[:date].tail(20)),
)
request = FamilyRequest(recipe["family_id"], recipe["seed"], recipe["path_ids"])
family, = run_monte_carlo(generate, [request])
assert family.generation_id == recipe["generation_id"]
```

Select the calendar and stock anchor before looking at future returns. If a
background jump hits the proposed onset, `OnsetCollision` excludes that
candidate for every sibling. Reuse the family ID and seed to pair innovations
across stress scenarios. When combining scenarios in one sample plan, give
each additional stress path a distinct private token to keep its series ID
unique. Set `v_stress` to 1.5 or 2.0 for the declared peak SD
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
