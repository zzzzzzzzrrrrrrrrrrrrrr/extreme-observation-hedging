"""The development roster isolates issuers, market windows and lag initialization."""

from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
observable_spec = importlib.util.spec_from_file_location(
    "step8_observables", NOTEBOOKS / "step8_observables.py"
)
observables = importlib.util.module_from_spec(observable_spec)
sys.modules[observable_spec.name] = observables
observable_spec.loader.exec_module(observables)
real_data_spec = importlib.util.spec_from_file_location(
    "step8_real_data", NOTEBOOKS / "step8_real_data.py"
)
real_data = importlib.util.module_from_spec(real_data_spec)
sys.modules[real_data_spec.name] = real_data
real_data_spec.loader.exec_module(real_data)
MODULE = "step8_development_inputs"
spec = importlib.util.spec_from_file_location(
    MODULE, Path(__file__).resolve().parents[1] / "notebooks" / f"{MODULE}.py"
)
design = importlib.util.module_from_spec(spec)
sys.modules[MODULE] = design
spec.loader.exec_module(design)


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
