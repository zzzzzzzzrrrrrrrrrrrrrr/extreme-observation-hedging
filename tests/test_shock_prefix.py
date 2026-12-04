"""Cross-check native marginalization against direct enumeration at every close."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp
from hedging.evaluation.shock_identification import HawkesDensity
from hedging.simulation.market_conditional import JumpLaw, ScoreVol


@pytest.fixture(scope="module")
def prefix(tmp_path_factory):
    path = tmp_path_factory.mktemp("stock-likelihood") / "prefix.so"
    src = Path(__file__).resolve().parents[1] / "src/hedging/evaluation/shock_prefix.c"
    subprocess.run(
        ["cc", "-O2", "-shared", "-fPIC", str(src), "-o", str(path)], check=True
    )
    fn = ctypes.CDLL(str(path)).shock_prefix
    fn.argtypes = [ctypes.c_int] * 4 + [
        np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ] * 5
    fn.restype = None
    return fn


@pytest.mark.parametrize("kind", ["B", "V"])
def test_all_six_prefixes_integrate_over_marks_and_anchors(prefix, kind):
    rng = np.random.default_rng(321903)
    gas = ScoreVol(0.15, 0.85, 0.10, 0.02, 4.0)
    law = JumpLaw(
        -1.5,
        1.5,
        (0.01, 0.1, 0.7),
        (0.06, 0.12, 0.05, 0.7, 0.25, 0.1),
        (0.7, 0.1, 0.1),
        (0.12, 0.8, 0.02, 0.05),
        (0.18, 0.6, 0.03, -0.05),
        (4.0, 0.8),
    )
    x = rng.normal(size=21) * 0.012
    env = rng.uniform(-0.2, 0.3, 21)
    den = HawkesDensity(gas, law, x / 0.012, env)
    y = 0.9 * x + rng.normal(size=21) * 0.015
    y[0] = 0.9 * x[0]
    y[10] = -0.15
    anchors = np.array(
        [[0.7, 0.012, np.log(0.35), 0.15, 0.04], [1.1, 0.018, np.log(0.65), 0.21, 0.12]]
    )
    amplitudes = (
        np.array([-0.2, 0.12, 0.7]) if kind == "B" else np.array([0.11, 0.29, 1.1])
    )
    marks = np.column_stack(
        [amplitudes, np.exp2(-1 / np.array([2.0, 10.0, 20.0])), np.log([0.2, 0.3, 0.5])]
    )
    params = np.array(
        [
            gas.location,
            gas.persistence,
            gas.feedback,
            gas.spill,
            gas.df,
            *law.body,
            den.log_body,
            law.cutoff,
            den.own,
            den.decay,
            *den.shape,
        ]
    )
    days = np.column_stack([y, x, den.hazard, den.mean, den.pp, *den.sp, den.spill])
    out = np.empty(21)
    prefix(
        int(kind == "V"),
        len(anchors),
        len(marks),
        21,
        anchors,
        marks,
        days,
        params,
        out,
    )
    paths = []
    for beta, scale, log_anchor, f0, c0 in anchors:
        for amp, decay, log_mark in marks:
            f, clock = f0, c0
            total = log_anchor + log_mark
            trajectory = []
            for t in range(21):
                shock = amp * decay**t
                value, f, clock = den.step(
                    t,
                    y[t],
                    x[t],
                    beta + (shock if kind == "B" else 0.0),
                    scale,
                    f,
                    clock,
                    mult=np.sqrt(1 + shock) if kind == "V" else 1.0,
                    require_jump=False if t == 0 else None,
                )
                total += value
                trajectory.append(total)
            paths.append(trajectory)
    horizons = [0, 1, 3, 5, 10, 20]
    np.testing.assert_allclose(
        out[horizons], logsumexp(paths, axis=0)[horizons], atol=1e-11
    )
