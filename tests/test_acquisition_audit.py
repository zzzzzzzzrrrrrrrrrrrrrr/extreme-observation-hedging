"""Distinguish a verified deduplication or security exit from matching counts."""

from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_dedup_claim_checks_all_fields_against_the_retained_image(tmp_path):
    check = runpy.run_path(str(SCRIPTS / "audit_observation_quality.py"))[
        "check_before_dedup"
    ]
    saved = pd.DataFrame(
        {
            "permno": [7, 8],
            "dlycaldt": pd.to_datetime(["2005-01-03"] * 2),
            "price": [12.5, 3.0],
        }
    )
    before = pd.concat([saved, saved.loc[[0] * 167]], ignore_index=True)
    path = tmp_path / "before.parquet"
    before.to_parquet(path, index=False)
    exact = check(path, saved)
    assert (
        exact["exact_duplicate_excess_rows"],
        exact["conflicting_keys"],
        exact["exact_dedup_reproduces_retained"],
    ) == (167, 0, True)
    before.loc[2, "price"] += 0.01
    before.to_parquet(path, index=False)
    changed = check(path, saved)
    assert (
        changed["excess_key_rows"],
        changed["exact_duplicate_excess_rows"],
        changed["conflicting_keys"],
        changed["exact_dedup_reproduces_retained"],
    ) == (167, 166, 1, False)


def test_equal_numbers_of_flags_and_absences_can_name_different_stocks():
    audit = runpy.run_path(str(SCRIPTS / "audit_cohort.py"))["security_evidence"]
    days = pd.date_range("2020-12-30", periods=2)
    # 7 stops without a flag. 8 is flagged on the final session and still has a record.
    rows = pd.DataFrame(
        {
            "permno": [7, 8, 8],
            "dlycaldt": days.take([0, 0, 1]),
            "dlyprevdt": pd.to_datetime(["2020-12-29", "2020-12-29", "2020-12-30"]),
            "dlyvol": [2.0, 1.0, np.nan],
            "dlyprcflg": ["TR", "TR", "DA"],
            "conditionaltype": "RW",
            "tradingstatusflg": ["A", "A", "D"],
            "dlydelflg": ["N", "N", "Y"],
            "dlyret": [0.0, 0.0, np.nan],
            "dlyretmissflg": ["NA", "NA", "DG"],
            "dlyretdurflg": ["D1", "D1", "MR"],
            "return_status": ["observed", "observed", "missing"],
        }
    )
    members = pd.DataFrame(index=pd.Index([7, 8], name="permno"))
    _, facts = audit(members, rows, days, pd.Series(days, index=days).shift())
    assert facts["distinct_flagged_permnos"] == facts["absent_at_final_close"] == 1
    assert facts["absent_and_flagged"] == 0
    assert facts["absent_without_flag"] == facts["present_and_flagged"] == 1


def test_rf_unit_reconciliation_requires_dated_nonzero_evidence_with_source_precision():
    compare = runpy.run_path(str(SCRIPTS / "audit_observation_quality.py"))[
        "compare_rf_units"
    ]
    sample = pd.DataFrame({"date": ["2007-01-03", "2007-01-04"], "rf": [0.0, 0.02]})
    observed = sample.assign(rf=[0.0, 0.0002])
    opts = dict(unit="percent", version="independent-example", decimal_atol=1e-9)
    assert compare(observed, sample, **opts)["supported_archived_unit"] == "decimal"
    assert compare(sample, sample, **opts)["supported_archived_unit"] == "percent"
    assert (
        compare(observed.assign(rf=0.0), sample.assign(rf=0.0), **opts)["status"]
        == "ambiguous"
    )
    with pytest.raises(ValueError, match="development"):
        compare(observed, sample.assign(date=["2007-01-03", "2020-01-02"]), **opts)
