"""Load the sealed development fit and its private marks without refitting."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from .background import JumpLaw, ScoreVol
from .break_calibration import CoupledArrivalStream
from .interventions import mixed_path
from .marks import EmpiricalMarks, event_scale

DGP_ID = "fixed-design-excess-stock-shocks"
DGP_VERSION = "final-netB-robust-v1"


@dataclass(frozen=True)
class FrozenStockLaw:
    fit_id: str
    volatility: ScoreVol
    jumps: JumpLaw
    market_sd: float
    marks: EmpiricalMarks
    o_rate: float
    prior_total_rate: float

    def mixture(self, market, epsilon, beta, background_jumps, rng, rf=0.0):
        """Unbalanced mixture on a supplied latent background, using the original coupled clock."""
        params = self.marks.params
        total = self.o_rate + sum(
            params[k]["rate"] for k in ("V", "short", "persistent")
        )
        clock = CoupledArrivalStream(rng, self.prior_total_rate, total)
        return mixed_path(
            market,
            epsilon,
            beta,
            background_jumps,
            self.marks,
            self.o_rate,
            clock,
            event_scale,
            rf,
        )


def load_frozen_law(
    *,
    final_fit,
    background_fit,
    v2_fit,
    o_marks,
    episode_marks,
    v_marks,
    expected_sha256,
):
    """Verify each supplied local file against the frozen development manifest."""

    def checked(name, expected):
        path = Path(name)
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected calibration digest for {path.name}")
        return path

    spec = json.loads(checked(final_fit, expected_sha256).read_text())
    if (spec["dgp_id"], spec["dgp_version"]) != (DGP_ID, DGP_VERSION):
        raise ValueError("Expected the final net-rate, robust-amplitude fit")
    bg = json.loads(checked(background_fit, spec["background"]).read_text())
    prior = json.loads(checked(v2_fit, spec["v2"]).read_text())
    o = pd.read_parquet(checked(o_marks, spec["source_marks"]["training-o.parquet"]))
    episodes = pd.read_parquet(
        checked(episode_marks, spec["source_marks"]["training-episodes.parquet"])
    )
    v = pd.read_parquet(checked(v_marks, spec["V_marks"]))
    params = spec["episodes"]
    persistent = params["persistent"]
    b = episodes.loc[episodes.kind.isin(["short", "persistent"])].copy()
    pb = b.loc[b.kind.eq("persistent")]
    if (
        prior["episodes"]["V"] != params["V"]
        or spec["O"] != prior["O"]
        or spec["O"]["samples"] != len(o)
        or params["short"]["rate"] != 0
        or persistent["rate"] <= 0
        or persistent["gain"] != prior["episodes"]["persistent"]["gain"]
        or pb.empty
        or not v.kind.eq("V").all()
        or v.empty
        or not np.allclose(pb.amplitude, pb.raw * persistent["gain"])
        or not np.isclose(pb.amplitude.abs().median(), spec["median_abs_B"])
    ):
        raise ValueError("Intervention marks do not implement the frozen specification")
    marks = EmpiricalMarks(o, pd.concat([b, v], ignore_index=True), params)
    old_total = spec["O"]["incremental"] + sum(
        prior["episodes"][k]["rate"] for k in ("V", "short", "persistent")
    )
    return FrozenStockLaw(
        expected_sha256,
        ScoreVol(**bg["B"]),
        JumpLaw(**bg["jumps"]),
        bg["market_sd"],
        marks,
        spec["O"]["incremental"],
        old_total,
    )
