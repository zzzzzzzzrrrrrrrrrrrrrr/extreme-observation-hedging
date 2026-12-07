"""Verify that source-built fixed-market calibration reaches the public generator."""

from dataclasses import asdict
import json
from pathlib import Path
import runpy
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from hedging.real_data import load_study_observations, wrds_cohort
from hedging.real_data.cohort_io import SPY_PERMNO
from hedging.reference.methods.ew import ReferenceSettings
from hedging.simulation import FamilyRequest, run_monte_carlo
from hedging.simulation.methods.fixed_market import (
    FixedMarketFamily,
    JumpLaw,
    ScoreVol,
    load_frozen_law,
)
from hedging.simulation.methods.fixed_market.fit_shocks import StockShockFit


@pytest.fixture(scope="module")
def entry():
    path = Path(__file__).resolve().parents[1] / "scripts/calibrate_fixed_market.py"
    return runpy.run_path(str(path))


@pytest.fixture
def extracted_study(tmp_path):
    """Run the public extractor with synthetic rows spanning both training boundaries."""
    sessions = pd.to_datetime(
        ["2005-12-30", "2006-01-03", "2007-04-02", "2009-12-31", "2010-01-04"]
    )
    factors = pd.DataFrame({"date": sessions, "rf": [0.03, 0.01, 0.02, 0.04, 0.08]})
    previous = pd.Series(sessions, index=sessions).shift(
        fill_value=pd.Timestamp("2005-12-29")
    )

    def query(sql, *, params):
        if sql == wrds_cohort.FACTORS_SQL:
            return factors
        assert sql == wrds_cohort.DAILY_SQL
        daily = pd.MultiIndex.from_product(
            [params[0], sessions], names=["permno", "dlycaldt"]
        ).to_frame(index=False)
        return daily.assign(
            dlyprevdt=daily.dlycaldt.map(previous),
            dlyret=np.where(daily.permno.eq(SPY_PERMNO), 0.05, -0.03),
            dlyvol=100,
            dlyprcflg="TR",
            conditionaltype="RW",
            tradingstatusflg="A",
            dlydelflg="N",
            dlyretmissflg="NA",
            dlyretdurflg="D1",
        )

    cohort = tmp_path / "membership.parquet"
    pd.DataFrame({"permno": range(500, 0, -1)}).to_parquet(cohort, index=False)
    study = tmp_path / "study"
    wrds_cohort.extract_cohort(
        "study", study, cohort_file=cohort, source=Mock(query=query)
    )
    return study


@pytest.mark.parametrize("unit,divisor", [("decimal", 1), ("percent", 100)])
def test_calibration_reads_extractor_partitions_and_records_their_hashes(
    entry, extracted_study, unit, divisor
):
    study = extracted_study
    assert "rf_unit" not in json.loads((study / "manifest.json").read_text())
    members, daily, rates, market, calendar, hashes = entry["load_training_study"](
        study, rf_unit=unit
    )
    sessions = pd.to_datetime(["2006-01-03", "2007-04-02", "2009-12-31"])
    assert calendar.sessions.equals(sessions)
    assert set(pd.to_datetime(daily.dlycaldt)) == set(sessions)
    assert len(daily) == 501 * len(sessions)
    np.testing.assert_array_equal(members, np.arange(500, 0, -1))
    expected_rf = np.array([0.01, 0.02, 0.04]) / divisor
    np.testing.assert_allclose(rates.rf, expected_rf)
    np.testing.assert_allclose(market, 0.05 - expected_rf)
    # The same extract and unit must yield the same market through the shared reader.
    history = load_study_observations(study, calendar=calendar, rf_unit=unit).history
    spy = history.at_session_closes().groupby("session").market_excess.first()
    np.testing.assert_allclose(spy.reindex(sessions), market)
    shards = sorted((study / "daily").glob("*.parquet"))
    assert len(shards) > 1
    expected_names = {p.relative_to(study).as_posix() for p in shards}
    parts = hashes["training_partitions"]
    assert set(parts) == expected_names | {"factors.parquet"}
    for name in parts:
        assert len(parts[name]["training_rows_sha256"]) == 64
        # Every source file in this fixture also contains out-of-training rows.
        assert "file_sha256" not in parts[name]


def test_mixed_file_receipt_depends_only_on_its_training_rows(entry, extracted_study):
    study = extracted_study
    path = sorted((study / "daily").glob("*.parquet"))[0]
    key = path.relative_to(study).as_posix()

    def receipts():
        *_, provenance = entry["load_training_study"](study, rf_unit="decimal")
        return provenance["training_partitions"]

    before = receipts()
    rows = pd.read_parquet(path)
    rows.loc[rows.dlycaldt.eq("2010-01-04"), "dlyret"] += 0.001
    rows.iloc[::-1].to_parquet(path, index=False)
    assert receipts() == before
    rows.loc[rows.dlycaldt.eq("2007-04-02"), "dlyret"] -= 0.004
    rows.to_parquet(path, index=False)
    after = receipts()
    assert before[key]["training_rows_sha256"] != after[key]["training_rows_sha256"]
    assert {name for name in before if before[name] != after[name]} == {key}


def test_out_of_training_row_groups_need_no_readable_returns(entry, extracted_study):
    study = extracted_study
    daily_path = sorted((study / "daily").glob("*.parquet"))[0]
    for path, date_col, return_col in (
        (daily_path, "dlycaldt", "dlyret"),
        (study / "factors.parquet", "date", "rf"),
    ):
        rows = pd.read_parquet(path).sort_values(date_col)
        rows_per_day = int(rows[date_col].value_counts().iloc[0])
        rows.to_parquet(path, index=False, row_group_size=rows_per_day)
        meta = pq.read_metadata(path)
        after_training = meta.row_group(meta.num_row_groups - 1)
        assert rows[date_col].iloc[-1] == pd.Timestamp("2010-01-04")
        # Both files retain valid dates and footers. Decoding the excluded return
        # column would fail, even if a reader tried to filter after the read.
        col = after_training.column(rows.columns.get_loc(return_col))
        with path.open("r+b") as stream:
            stream.seek(col.dictionary_page_offset)
            stream.write(b"\xff" * 8)

    _, daily, rf, market, *_ = entry["load_training_study"](study, rf_unit="percent")
    assert len(daily) == 501 * 3
    np.testing.assert_allclose(rf.rf, [0.0001, 0.0002, 0.0004])
    np.testing.assert_allclose(market, 0.05 - rf.rf)


def test_training_unit_requires_evidence_and_rejects_conflicting_declarations(
    entry, extracted_study
):
    study = extracted_study
    load = entry["load_training_study"]
    with pytest.raises(ValueError, match="(?i)unit"):
        load(study)
    path = study / "manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, "rf_unit": "percent"}))
    _, _, rates, *_ = load(study)
    np.testing.assert_allclose(rates.rf, [0.0001, 0.0002, 0.0004])
    with pytest.raises(ValueError, match="(?i)unit"):
        load(study, rf_unit="decimal")


def test_training_residuals_use_prior_fit_and_full_market_clock(entry):
    x = np.array([0.01, -0.04, 0.02, -0.01, 0.03, 0.00])
    y = np.array([0.02, np.nan, -0.03, 0.04, -0.02, 0.08])
    cfg = ReferenceSettings(half_life=1.5, min_observations=2, shrinkage=0.25)
    expected = np.full(len(y), np.nan)
    for t in range(len(y)):
        past = np.flatnonzero(np.isfinite(y[:t]))
        if len(past) < cfg.min_observations or not np.isfinite(y[t]):
            continue
        weights = np.exp2(-(t - 1 - past) / cfg.half_life)
        mx, my = np.average([x[past], y[past]], axis=1, weights=weights)
        slope = np.sum(weights * (x[past] - mx) * (y[past] - my)) / np.sum(
            weights * (x[past] - mx) ** 2
        )
        shrunk = (1 - cfg.shrinkage) * slope + cfg.shrinkage
        expected[t] = y[t] - (my + shrunk * (x[t] - mx))
    actual = entry["reference_residuals"](x, y, cfg)
    np.testing.assert_allclose(actual, expected, equal_nan=True, atol=1e-13)
    # Independent stock histories share the market clock when nulls are fitted in batches.
    other = np.array([0.01, 0.03, np.nan, -0.02, 0.05, np.nan])
    batched = entry["reference_residuals"](x, np.column_stack([y, other]), cfg)
    np.testing.assert_allclose(batched[:, 0], expected, equal_nan=True, atol=1e-13)
    np.testing.assert_allclose(
        batched[:, 1], entry["reference_residuals"](x, other, cfg), equal_nan=True
    )


def test_new_freeze_drives_paired_paths_and_detects_mark_substitution(entry, tmp_path):
    vol = ScoreVol(0, 0.8, 0.1, 0.04, 5.0)
    jumps = JumpLaw(
        -2.0,
        2.0,
        (0.0, 0.0, 0.5),
        (0.0, 0.0, 0.0, 0.5, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.1, 0.5, 0.0, 0.0),
        (0.2, 0.4, 0.0, 0.0),
        (5.0, 0.8),
    )
    bg = {"B": asdict(vol), "jumps": asdict(jumps), "market_sd": 0.01}
    o = pd.DataFrame(
        {
            "amplitude": [-6.0, 5.0, -5.0, 6.0],
            "fraction": [0, 0, 0.2, 0.4],
            "subtype": [0, 0, 1, 1],
        }
    )
    episodes = pd.DataFrame(
        {
            "kind": ["short", "persistent", "persistent"],
            "raw": [-3.0, -2.0, 2.0],
            "amplitude": [-1.5, -1.0, 1.0],
        }
    )
    prior = {
        "V": {"rate": 0.002, "half": 3, "gain": 1},
        "short": {"rate": 0.001, "half": 2, "gain": 0.5},
        "persistent": {"rate": 0.002, "half": 10, "gain": 0.5},
    }
    final = {**prior, "short": {**prior["short"], "rate": 0.0}}
    marks = StockShockFit(
        o_marks=o,
        episode_marks=episodes,
        v_marks=pd.DataFrame({"kind": ["V"], "raw": [1.5], "amplitude": [1.5]}),
        o_fit={"samples": len(o), "incremental": 0.0},
        v2_episodes=prior,
        net_b_episodes=final,
        final_episodes=final,
        median_abs_b=1.0,
        null_guard_counts=[0, 0],
    )
    inputs = entry["write_law"](tmp_path, bg, marks)
    law = load_frozen_law(**inputs)
    dates = pd.bdate_range("2008-04-02", periods=50)
    market = pd.Series(0.01 * np.sin(np.arange(len(dates))), index=dates)
    generator = FixedMarketFamily(
        law, market, 0.75, 0.015, 30, previous_session=pd.Timestamp("2008-04-01")
    )
    request = FamilyRequest("calibration-test", 9, dict(N=1, O=2, V=3, B=4))
    (family,) = run_monte_carlo(generator, [request])
    observed = family.history.at_session_closes()
    for _, stock in observed.groupby("series_id"):
        np.testing.assert_array_equal(
            stock.sort_values("session").market_excess, market
        )
    truth = family.truth
    assert set(truth.mechanism) == set(request.path_ids)
    onset = truth.loc[truth.session.eq(dates[30])].set_index("mechanism")
    assert (
        not onset.loc["N", "shock_start"]
        and onset.loc[["O", "V", "B"], "shock_start"].all()
    )
    assert abs(onset.loc["B", "true_beta"] - 0.75) == pytest.approx(1.0)
    assert onset.loc["V", "residual_multiplier"] == pytest.approx(np.sqrt(2.5))

    # A different, valid mark table must fail even though its schema is unchanged.
    o.assign(amplitude=o.amplitude + 0.25).to_parquet(inputs["o_marks"], index=False)
    with pytest.raises(ValueError, match="digest"):
        load_frozen_law(**inputs)
