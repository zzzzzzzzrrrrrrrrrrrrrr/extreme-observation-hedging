"""Run the fixed-market family interface with invented inputs and no data files."""

import argparse

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.fixed_market import (
    FixedMarketFamily,
    FrozenStockLaw,
    JumpLaw,
    OnsetCollision,
    ScoreVol,
)


class ToyMarks:
    """Hand-set magnitudes and decay times solely for this example."""

    def draw(self, kind, size, rng):
        magnitude, decay = {"O": (3.25, 0.25), "V": (0.96, 3.0), "B": (0.4, 8.0)}[kind]
        amplitude = np.full(size, magnitude)
        if kind in ("O", "B"):
            amplitude *= rng.choice([-1, 1], size=size)
        return amplitude, np.full(size, decay), np.zeros(size, bool)


def demo_paths(seed=41):
    """Return an illustrative table of outcomes and known truth, explicitly synthetic."""
    market_rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2008-09-02", periods=56)
    market = pd.Series(market_rng.normal(0.0, 0.012, len(dates)), index=dates)
    law = FrozenStockLaw(
        fit_id="synthetic-demo-v1",
        volatility=ScoreVol(
            location=0.0, persistence=0.85, feedback=0.06, spill=0.02, df=7.0
        ),
        jumps=JumpLaw(
            market_cut=-2.0,
            cutoff=2.5,
            market_clock=(0.02, 0.08, 0.6),
            stock_clock=(0.012, 0.025, 0.015, 0.65, 0.01, 0.02),
            mark_sign=(0.0, 0.1, 0.0),
            positive_tail=(0.12, 0.25, 0.0, 0.0),
            negative_tail=(0.15, 0.3, 0.0, 0.0),
            body=(7.0, 0.8),
        ),
        market_sd=0.012,
        marks=ToyMarks(),
        o_rate=0.0,
        prior_total_rate=0.0,
    )
    generate = FixedMarketFamily(
        law,
        market,
        base_beta=0.8,
        residual_scale=0.018,
        onset=30,
        previous_session=pd.Timestamp("2008-08-29"),
    )
    tokens = {kind: i for i, kind in enumerate(MECHANISMS)}
    # Reschedule all four siblings together when the background jumps at onset.
    for attempt in range(64):
        request = FamilyRequest(f"synthetic-demo-{attempt}", seed, tokens)
        try:
            (family,) = run_monte_carlo(generate, [request])
            break
        except OnsetCollision:
            continue
    else:
        raise RuntimeError("No collision-free synthetic family for this seed")
    observations = family.history.at_session_closes()
    keys = ["series_id", "session"]
    truth = family.truth[
        [
            *keys,
            "mechanism",
            "true_beta",
            "shock_start",
            "residual_multiplier",
            "is_warmup",
        ]
    ]
    # Publish a teaching table with its own provenance rather than the empirical-law
    # labels used by the shared generator. The known mechanism is displayed for inspection.
    paths = observations[[*keys, "market_excess", "stock_excess"]].merge(
        truth, on=keys, validate="one_to_one"
    )
    paths.insert(0, "source", "synthetic-demo-v1")
    paths.attrs.clear()
    return paths.sort_values(["mechanism", "session"]).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    paths = demo_paths(args.seed)
    onset = paths.loc[~paths.is_warmup].session.min()
    print(
        f"Synthetic demo v1 | seed {args.seed} | {paths.session.nunique()} invented market sessions"
    )
    print("All market returns, stock coefficients and shock marks are synthetic.")
    print(f"First intervention session: {onset.date()}")
    print(
        paths.loc[
            paths.session.eq(onset),
            [
                "mechanism",
                "market_excess",
                "stock_excess",
                "true_beta",
                "residual_multiplier",
            ],
        ]
        .set_index("mechanism")
        .loc[list(MECHANISMS)]
        .to_string(float_format="{:.5f}".format)
    )
