# Three-experiment beta simulator (`beta_experiments`)

This simulator implements the Monte Carlo design in *When should extreme
observations change a hedge? Simulation research extension* (methodology note,
8 December 2026). It is in `hedging.simulation.methods.beta_experiments`. It
follows the team's simulation contract: it is a `FamilyGenerator` for
`run_monte_carlo`, and it returns a verified `SimulationOutput` with the
observable history, the truth and the path manifest.

All parameter values are proposals from the note. None of them is a
team-approved calibration.

## How the experiments map to the team's paths

| Note | Team path | What differs from N |
|---|---|---|
| Experiment 1: Gaussian baseline | `N` | — (random-walk beta, Gaussian residuals) |
| Experiment 2: observation shocks | `O` | `additive_shock` after the warm-up; same beta path |
| Experiment 3: structural beta change | `B` | a permanent jump `beta_jump` at the event τ |
| Variance-matched sensitivity (§3.2) | `V` | `residual_multiplier = sqrt((1-p)+pk²)` from τ onwards |

DGP for each session:

```
beta_t = beta_{t-1} + state_sd * u_t + J_t
y_t    = alpha + beta_t * x_t + m_t * residual_sd * z_t + A_t
```

- All paths in a family share `u`, `z` and the market `x`.
- The default length is 313 sessions: 252 clean warm-up sessions, the event
  τ = 253 (the manifest's `first_signal_session`) and 60 post-event sessions.

Three designs are available for the `O` path (`observation_design`):

- **`mixture`**: from τ onwards, each session is contaminated with probability
  p. A contaminated session gets `A_t = (k-1)·sqrt(R)·z_t`, so the residual
  mixture is `(1-p)N(0,R) + pN(0,k²R)`.
- **`isolated`**: a single forced shock of `isolated_shock` at τ, with no
  later contamination.
- **`matched`**: `A_τ = beta_jump · x_τ`. The O and B paths then have the same
  return on the event day.

The truth table includes the team's extra columns, plus `is_event`.

## Usage

```python
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods import beta_experiments as bx

ids = {"N": "n", "O": "o", "B": "b"}            # V is optional
grid = bx.scenario_grid()                       # core, p×k cells, ±Δβ cells
for name, settings in grid.items():
    families = run_monte_carlo(
        bx.BetaExperimentFamily(settings),      # Gaussian market (unit tests)
        [FamilyRequest(f"{name}-{i}", i, ids) for i in range(5000)],
    )
```

**Historical SPY.** Pass one development window per replication. The
generator rejects any window that ends after 2014.

```python
window, previous = bx.draw_market_window(spy_excess, settings, rng)
gen = bx.BetaExperimentFamily(settings, market=window, previous_session=previous)
```

**Pairing.** Families with the same seed and the same market window share
every draw, whatever their family ID or cell, and they get the same
`innovation_group_id`. Pair cells by reusing the seed; use different seeds for
independent replications.

**Pilot.** `bx.PILOT` reproduces the fixed-event pilot in §4 of the note: SPY
+6% at τ, no residual at τ, a +3% shock on O, and beta 1 → 1.5 on B.
`tests/test_beta_experiments.py` runs the note's Kalman/WoLF appendix filter on
the observable history only. It checks the event revisions (0.19 vs 0.085) and
the signs of the WoLF gain (positive for the temporary shock, about −6% for the
jump).

## Scoring: over- and under-capture of the true beta

`hedging.evaluation.score_capture` works with any estimator's `beta_after`
rows. It compares each estimate's change since the session before the event
with the true beta's change, over the horizons you choose:

- **Over-capture** means the estimate moved further toward the event than the
  true beta did, for example a revision after a temporary shock.
- **Under-capture** means the estimate moved less than the true beta did, for
  example lagging a permanent jump.

The event's direction comes from its pull,
`beta_jump + additive_shock / x` on the event day. `summarize_capture` reports
the means and the median capture ratio for each mechanism and horizon.

| Pilot, mean of 100 paths | Kalman | WoLF | EW63 | EW252 |
|---|---|---|---|---|
| B: under-capture of a +0.5 jump, day 0 → 60 | 0.31 → 0.10 | 0.42 → 0.17 | 0.39 → 0.22 | 0.44 → 0.33 |
| O: over-capture of a temporary shock, day 0 → 60 | 0.19 → 0.08 | 0.08 → 0.06 | 0.11 → 0.07 | 0.06 → 0.05 |

Every method under-captures the jump and over-captures the shock. Methods
differ in where they sit on this trade-off.

## Not included yet

- **Per-stock calibration** (α, β₀, R and q_true from the development data).
  Settings take these values directly.
- **The estimators.** The Kalman and WoLF filters, EWLS and ACB belong under
  `hedging.models` and are not implemented there yet.
- **The note's sample split.** The note proposes development 2006–2012,
  validation 2013–2015 and final 2016–2025. This differs from the team's
  protocol, so the research owner must agree on a split before any
  calibration on real data.
