"""The development roster isolates issuers, market windows and lag initialization."""

from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from hedging.real_data import step8_study as real_data

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def notebook(name):
    spec = importlib.util.spec_from_file_location(name, NOTEBOOKS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


notebook("step8_observables")
delivery = notebook("step8_sample_delivery")
design = notebook("step8_development_inputs")


def test_role_bounds_cover_features_stress_siblings_and_targets_without_reusing_stock():
    dates = pd.bdate_range("2006-01-03", "2014-12-31")
    names = np.arange(1000, 1100)
    anchors = pd.DataFrame(
        [
            (sid, pd.Timestamp(day), beta, scale)
            for sid in names
            for day, beta, scale in [
                ("2007-04-30", 0.6, 0.01),
                ("2009-12-31", 1.6, 0.04),
            ]
        ],
        columns=["series_id", "session", "beta_after", "residual_sd"],
    )
    inputs = dict(
        anchors=anchors,
        market=pd.Series(0.001, index=dates),
        cohort=pd.DataFrame({"permno": names, "size_quintile": names % 5 + 1}),
    )
    split, draws = design.roster(inputs)
    assert split.stock_id.nunique() == len(names) == len(split)
    assert len({j.family for j in draws}) == len({j.seed for j in draws}) == len(draws)
    used = {role: set() for role in design.ROLE_YEARS}
    for draw in draws:
        whole = dates[draw.start - 20 : draw.start + design.SIZE]
        used[draw.role].update(whole)
        assert pd.Timestamp(draw.anchor_date) < dates[draw.start]
        assert (draw.beta, draw.scale) in {(0.6, 0.01), (1.6, 0.04)}
        assert design.PRE <= draw.onset and draw.onset + 26 < design.SIZE
        assert whole[0].year >= 2006
        assert whole[-1].year <= 2014
    for a, days in used.items():
        assert all(
            not days.intersection(others) for b, others in used.items() if a != b
        )
    assert [asdict(j) for j in draws] == [asdict(j) for j in design.roster(inputs)[1]]


def test_upstream_and_legacy_stratum_columns_are_checked_before_group_assignment():
    import pytest

    cohort = pd.DataFrame({"size_stratum": [1, 5], "size_quintile": ["1", "5"]})
    for fields in (["size_stratum"], ["size_quintile"], list(cohort)):
        assert real_data.size_quintiles(cohort[fields]).tolist() == [1, 5]
    with pytest.raises(ValueError, match="strata must agree"):
        real_data.size_quintiles(cohort.assign(size_stratum=[5, 1]))
    with pytest.raises(ValueError, match="integers 1"):
        real_data.size_quintiles(cohort.assign(size_quintile=[0, 5]))


def test_mixed_date_fragment_distinguishes_changed_training_from_later_development(
    tmp_path,
):
    from datetime import date

    path = tmp_path / "factors.parquet"
    days = [date(s, 1, 4) for s in (2005, 2006, 2009, 2010, 2014, 2015)]

    def receipts(rates):
        pd.DataFrame({"date": days, "rf": rates}).to_parquet(path, index=False)
        train, dev = {}, {}
        table = real_data._market_sources(
            tmp_path, path.name, "date", ["date", "rf"], ["date"], train, dev
        )
        assert table.date.tolist() == days[1:-1]
        return train, dev

    source = [0.0] * len(days)
    train, dev = receipts(source)
    external = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert receipts(external) == (train, dev)
    new_train, new_dev = receipts([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    assert new_train == train and new_dev != dev
    new_train, new_dev = receipts([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    assert new_train != train and new_dev != dev


def test_study_rejects_absent_spy_and_unknown_terminal_status(tmp_path, monkeypatch):
    import json
    import pytest

    spy = real_data.SPY_PERMNO
    days = pd.DatetimeIndex([real_data.FIRST, real_data.LAST])
    cohort = tmp_path / "cohort.parquet"
    pd.DataFrame({"permno": range(1, 501), "size_quintile": 1}).to_parquet(cohort)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "spy_permno": spy,
                "date_bounds": [str(day.date()) for day in days],
                "inclusive_end": True,
            }
        )
    )
    source = {
        "rf_unit": "decimal",
        "cohort.parquet": design.sha(cohort),
        "training_partitions": {},
    }
    stock = pd.DataFrame(
        {
            "permno": 1,
            "dlycaldt": days,
            "dlyprevdt": [pd.Timestamp("2005-12-30"), days[0]],
            "dlyret": 0.01,
            "dlyvol": 10,
            "dlyprcflg": "TR",
            "conditionaltype": "RW",
            "tradingstatusflg": "A",
            "dlydelflg": "N",
            "dlyretmissflg": "NA",
            "dlyretdurflg": "D1",
        }
    )
    daily = stock
    rates = pd.DataFrame({"date": days, "rf": 0.0})
    monkeypatch.setattr(
        real_data,
        "_market_sources",
        lambda _study, name, *a, **kw: daily if name == "daily" else rates,
    )
    with pytest.raises(ValueError, match="development SPY and RF session chain"):
        real_data.study_design(tmp_path, source, rf_unit="decimal")
    daily = pd.concat([stock, stock.assign(permno=spy)], ignore_index=True)
    np.testing.assert_array_equal(
        real_data.study_design(tmp_path, source, rf_unit="decimal")["market"],
        [0.01, 0.01],
    )
    daily.loc[daily.permno.eq(spy) & daily.dlycaldt.eq(days[-1]), "dlydelflg"] = pd.NA
    with pytest.raises(ValueError, match="observed, nonterminal"):
        real_data.study_design(tmp_path, source, rf_unit="decimal")


def test_verified_global_delivery_matches_independent_horizon_and_stress_oracles(
    tmp_path,
):
    """Two families on one clock exercise split isolation, independent windows and ordinary/stress IDs."""
    from runpy import run_path
    from types import SimpleNamespace
    from hedging.reference.methods.ew import ReferenceSettings
    from hedging.simulation.methods.fixed_market import (
        FrozenStockLaw,
        ScoreVol,
        JumpLaw,
    )

    toy = run_path(str(NOTEBOOKS.parent / "scripts/demo_fixed_market.py"))["ToyMarks"]()
    law = FrozenStockLaw(
        "synthetic-test",
        ScoreVol(0, 0.85, 0.06, 0.02, 7),
        JumpLaw(
            -2,
            2.5,
            (0.0, 0.0, 0.5),
            (0.0, 0.0, 0.0, 0.5, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.1, 0.25, 0.0, 0.0),
            (0.1, 0.25, 0.0, 0.0),
            (7.0, 0.8),
        ),
        0.012,
        toy,
        0.0,
        0.0,
    )
    market = pd.Series(
        np.random.default_rng(110).normal(0, 0.01, 410),
        index=pd.bdate_range("2008-01-03", periods=410),
    )
    inputs = dict(
        market=market,
        law=law,
        settings=ReferenceSettings(half_life=126, min_observations=126, shrinkage=0.1),
    )
    design.setup_worker(inputs, tmp_path)
    jobs = [
        design.Draw(role, role, s, 25 + s, 21, onset, 0.8, 0.012, "2006-01-31", 2)
        for role, s, onset in [("training", 63, 253), ("test", 48, 256)]
    ]
    for job in jobs:
        (tmp_path / job.role).mkdir()
    admissions = design.planned_draws(
        SimpleNamespace(map=lambda fn, items, chunksize: map(fn, items)),
        inputs,
        tmp_path,
        jobs,
    )
    admissions.to_csv(tmp_path / "family-admissions.csv", index=False)
    assert admissions.accepted.all()
    global_plan = delivery.load_sample_plan(tmp_path)
    assert len(global_plan.paths) == 10
    for job in jobs:
        plan, batches, windows = delivery.load_sample_population_inputs(
            tmp_path, job.role
        )
        assert plan.plan_id == global_plan.plan_id
        assert set(windows) == set(batches[0].path_ids)
        assert len(windows) == 4
        tape = pd.read_parquet(tmp_path / job.role / (job.family + ".parquet"))
        assert (
            tape.groupby("variant").series_id.nunique().sum()
            == tape.series_id.nunique()
        )
        assert not tape.loc[tape.relative_day.lt(0), "supervised"].any()
        assert (
            not tape.loc[~tape.supervised, ["true_beta_h2", "true_beta_h3"]]
            .notna()
            .any()
            .any()
        )
        for _, g in tape.groupby("series_id"):
            g = g.sort_values("session").reset_index(drop=True)
            mask = g.supervised
            assert mask.sum() == design.PRE + design.SIGNALS - job.onset
            for h in (2, 3):
                np.testing.assert_array_equal(
                    g.loc[mask, f"true_beta_h{h}"], g.true_beta.shift(-h).loc[mask]
                )
        assert len(batches[0].features) == 4 * (design.PRE + design.SIGNALS - job.onset)
    import pytest

    sample = tmp_path / admissions.sample_file.iat[0]
    sample.write_bytes(b"unexpected sample contents")
    with pytest.raises(ValueError, match="hash mismatch"):
        delivery.load_sample_population_inputs(tmp_path, "training")
