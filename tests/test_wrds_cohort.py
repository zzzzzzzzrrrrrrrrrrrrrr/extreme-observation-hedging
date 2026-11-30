"""Bounded studies use synthetic WRDS responses and temporary local Parquet files."""

from contextlib import nullcontext
from datetime import date, datetime, timezone
from decimal import Decimal
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from finance_data_access import WRDSConfig
from hedging.real_data import wrds_cohort as wrds
from hedging.real_data.cohort_io import (
    SPY_PERMNO,
    load_fixed_cohort,
    positive_permnos,
)
from hedging.observations import PairSelection, TradingCalendar
from hedging.real_data import load_study_observations, prepare_ciz_observations
from hedging.real_data.universe import formation_coverage, formation_eligible_pool


@pytest.fixture
def membership(tmp_path):
    path = tmp_path / "membership.parquet"
    frame = pd.DataFrame(
        {"permno": range(500, 0, -1), "size_stratum": [1, 2, 3, 4, 5] * 100}
    )
    frame.to_parquet(path, index=False)
    return path


class SyntheticSource:
    """A short December 2005 history for each explicitly requested security."""

    def __init__(self):
        self.calls = []

    def query(self, sql, *, params):
        self.calls.append((sql, params))
        limit = params[-1]
        assert sql.strip().endswith("LIMIT %s") and sql.count("%s") == len(params)
        assert isinstance(limit, int) and limit >= 1
        session = pd.Timestamp("2005-12-30")
        previous = pd.Timestamp("2005-12-29")
        if sql == wrds.SNAPSHOT_SQL:
            rows = pd.DataFrame(
                {
                    "permno": range(1, 502),
                    "permco": range(1, 502),
                    "dlycaldt": session,
                    "ticker": "SYN",
                    "dlycap": 100,
                    "siccd": 1234,
                    "securitytype": "EQTY",
                    "securitysubtype": "COM",
                    "sharetype": "NS",
                    "issuertype": "CORP",
                    "usincflg": "Y",
                    "primaryexch": "N",
                    "conditionaltype": "RW",
                    "tradingstatusflg": "A",
                    "dlydelflg": "N",
                }
            )
        elif sql == wrds.FACTORS_SQL:
            rows = pd.DataFrame({"date": [session], "rf": [0.001]})
        elif sql == wrds.FORMATION_FACTORS_SQL:
            rows = pd.DataFrame({"date": [previous, session], "rf": 0.001})
        else:
            assert sql in {wrds.DAILY_SQL, wrds.HISTORY_SQL}
            rows = pd.DataFrame(
                {
                    "permno": params[0],
                    "dlycaldt": session,
                    "dlyprevdt": previous,
                    "dlyprcflg": "TR",
                    "dlyretmissflg": "NA",
                    "dlyret": [0.01 if i == SPY_PERMNO else -0.02 for i in params[0]],
                    "dlyvol": 200,
                    "conditionaltype": "RW",
                    "tradingstatusflg": "A",
                    "dlydelflg": "N",
                    "dlyretdurflg": "D1",
                }
            )
            if sql == wrds.HISTORY_SQL:
                earlier = rows.assign(
                    dlycaldt=previous,
                    dlyprevdt=pd.Timestamp("2005-12-28"),
                    dlyret=-rows.dlyret,
                )
                rows = pd.concat([earlier, rows]).sort_values(["permno", "dlycaldt"])
        return rows.head(limit)


def test_exact_permno_conversion_preserves_index_and_large_values():
    index = pd.Index(["c", "a", "b", "d"])
    values = pd.Series(
        [2.0, 2**53 + 1, str(2**63 - 1), Decimal("12.000")], index=index, name="member"
    )
    expected = pd.Series(
        [2, 2**53 + 1, 2**63 - 1, 12], index=index, name="member", dtype="int64"
    )
    pd.testing.assert_series_equal(positive_permnos(values, "Input"), expected)
    assert positive_permnos([2**53 + 1, 1.0], "Input").tolist() == [2**53 + 1, 1]
    nullable = pd.Series([91, 23], dtype="Int64")
    pd.testing.assert_series_equal(
        positive_permnos(nullable, "Input"), nullable.astype("int64")
    )
    categories = pd.Series(pd.Categorical(["1", "2"], categories=["1", "2", "?"]))
    assert positive_permnos(categories, "Input").tolist() == [1, 2]


@pytest.mark.parametrize(
    "value",
    [
        True,
        np.bool_(True),
        0,
        -2,
        22.5,
        np.inf,
        None,
        "not-an-id",
        "123.0000000000000000000001",
        2**63,
        str(2**63),
        np.timedelta64(1, "D"),
        Decimal("sNaN"),
    ],
)
def test_invalid_permnos_fail_before_cast(value):
    with pytest.raises(ValueError, match="Input requires positive integer PERMNOs"):
        positive_permnos(pd.Series([value]), "Input")


@pytest.mark.parametrize("problem", ["duplicate", "SPY", "fraction", "count", "column"])
def test_invalid_saved_membership_never_opens_source(
    tmp_path, membership, problem, monkeypatch
):
    frame = pd.read_parquet(membership)
    if problem == "column":
        frame = frame.drop(columns="permno")
    elif problem == "count":
        frame = frame.iloc[:-1]
    else:
        # String storage exercises validation before a floating or integer conversion.
        frame["permno"] = frame.permno.astype(str)
        frame.loc[0, "permno"] = {
            "duplicate": "0499",
            "SPY": str(SPY_PERMNO),
            "fraction": "500.1",
        }[problem]
    frame.to_parquet(membership, index=False)
    opener = Mock(side_effect=AssertionError("invalid membership opened a provider"))
    monkeypatch.setattr(wrds, "_wrds_source", opener)
    with pytest.raises(ValueError, match="cohort"):
        wrds.extract_cohort("study", tmp_path / "study", cohort_file=membership)
    opener.assert_not_called()
    assert list(tmp_path.iterdir()) == [membership]


def test_formation_extract_supplies_eligible_pool_diagnostics(tmp_path, membership):
    source = SyntheticSource()
    destination = tmp_path / "formation"
    result = wrds.extract_cohort("formation", destination, source=source)
    assert result == json.loads((destination / "manifest.json").read_text())
    assert result["spy_permno"] == SPY_PERMNO
    assert datetime.fromisoformat(result["extracted_at_utc"]).tzinfo == timezone.utc
    assert result["date_bounds"] == ["2004-12-01", "2005-12-30"]
    assert result["inclusive_end"] is True
    assert result["rows"] == {
        "snapshot": 501,
        "calendar": 2,
        "market": 2,
        "history": 1002,
        "factors": 2,
    }
    snap, market_query, *batches, rf_query = source.calls
    assert snap[0] == result["queries"]["snapshot"]
    assert snap[1][0] == "2005-12-30" and 501 < snap[1][1] <= 20001
    # The inclusive formation period can supply at most one row per ID/day.
    first, last = map(date.fromisoformat, result["date_bounds"])
    days = (last - first).days + 1
    history_sql = result["queries"]["calendar_and_history"]
    assert all(
        field in history_sql for field in ("dlyprevdt", "dlyretmissflg", "dlyprcflg")
    )
    assert all(
        clause in history_sql
        for clause in ("permno = ANY(%s)", "dlycaldt >= %s", "dlycaldt <= %s")
    )
    assert market_query[0] == history_sql
    assert market_query[1] == (
        [SPY_PERMNO],
        "2004-12-01",
        "2005-12-30",
        days + 1,
    )
    requested = []
    for sql, (ids, start, end, limit) in batches:
        assert sql == history_sql and [start, end] == result["date_bounds"]
        assert 0 < len(ids) <= 200 and 1 < limit <= len(ids) * days + 1
        requested.extend(ids)
    assert sorted(requested) == list(range(1, 502))
    assert rf_query == (
        result["queries"]["factors"],
        (*result["date_bounds"], days + 1),
    )
    assert "date <= %s" in rf_query[0]

    snapshot = pd.read_parquet(destination / "snapshot.parquet")
    history = pd.read_parquet(destination / "history")
    market = pd.read_parquet(destination / "market.parquet")
    factors = pd.read_parquet(destination / "factors.parquet")
    dates = pd.read_parquet(destination / "calendar.parquet")
    pd.testing.assert_frame_equal(dates, market[["dlycaldt"]])
    assert market.permno.eq(SPY_PERMNO).all()
    pool = formation_eligible_pool(
        snapshot,
        history,
        dates.dlycaldt,
        lookback_sessions=2,
        min_return_days=2,
        min_trading_days=2,
    )
    prepared = prepare_ciz_observations(
        pd.concat([history, market], ignore_index=True),
        factors,
        pool.permno,
        market_id=SPY_PERMNO,
        calendar=TradingCalendar(dates.dlycaldt, previous_session="2005-12-28"),
        rf_unit="decimal",
    )
    coverage = formation_coverage(
        load_fixed_cohort(membership),
        pool,
        prepared.history,
        min_paired_sessions=2,
        pair_selection=PairSelection(
            stock_terminal=False,
            stock_unknown=False,
            market_terminal=False,
            market_unknown=False,
        ),
    )
    assert len(coverage) == 501
    assert coverage.in_saved_cohort.sum() == 500
    assert coverage.paired_sessions.eq(2).all()
    np.testing.assert_allclose(coverage.stock_spy_correlation, -1)


def test_study_cli_extract_round_trip(tmp_path, membership, monkeypatch, capsys):
    source = SyntheticSource()
    adapter = Mock(return_value=nullcontext(source))
    config = WRDSConfig(statement_timeout_ms=0)
    from_env = Mock(return_value=config)
    monkeypatch.setattr(wrds.WRDSConfig, "from_env", from_env)
    monkeypatch.setattr(wrds, "WRDSAdapter", adapter)
    destination = tmp_path / "study"
    wrds.main(["study", str(destination), "--cohort", str(membership)])
    from_env.assert_called_once_with(env_file=None)
    assert adapter.call_args.args[0].statement_timeout_ms == 60_000
    result = json.loads((destination / "manifest.json").read_text())
    assert (
        result["rows"]
        == json.loads(capsys.readouterr().out)
        == {"cohort": 500, "daily": 501, "factors": 1}
    )
    assert result["date_bounds"] == ["2005-01-01", "2026-01-01"]
    assert result["inclusive_end"] is False
    cohort = load_fixed_cohort(destination / "cohort.parquet")
    pd.testing.assert_frame_equal(cohort, pd.read_parquet(membership))
    start_date, stop_date = map(date.fromisoformat, result["date_bounds"])
    days = (stop_date - start_date).days  # exclusive study end
    requested = []
    for sql, (ids, start, end, limit) in source.calls[:-1]:
        assert sql == result["queries"]["daily"] and "dlycaldt < %s" in sql
        assert 0 < len(ids) <= 30 and 1 < limit <= len(ids) * days + 1
        assert [start, end] == result["date_bounds"]
        requested.extend(ids)
    assert sorted(requested) == [*range(1, 501), SPY_PERMNO]
    assert source.calls[-1] == (
        result["queries"]["factors"],
        (*result["date_bounds"], days + 1),
    )
    # Use the actual saved-study reader. A writer/reader manifest mismatch,
    # wrong membership or lost market leg must fail the same round trip as users.
    calendar = TradingCalendar(["2005-12-30"], previous_session="2005-12-29")
    prepared = load_study_observations(
        destination, calendar=calendar, rf_unit="decimal"
    )
    observations = prepared.history.at_session_closes()
    assert observations.series_id.tolist() == cohort.permno.tolist()
    assert observations.paired_return_available.all()
    np.testing.assert_allclose(observations.stock_excess, -0.021)
    np.testing.assert_allclose(observations.market_excess, 0.009)


def test_cumulative_cap_aborts_without_publishing_partial_batches(
    tmp_path, membership, monkeypatch
):
    monkeypatch.setattr(wrds, "_DAILY_CAP", 32)
    source = SyntheticSource()
    with pytest.raises(ValueError, match="daily"):
        wrds.extract_cohort(
            "study", tmp_path / "study", cohort_file=membership, source=source
        )
    assert [params[-1] for _, params in source.calls] == [33, 3]
    assert list(tmp_path.iterdir()) == [membership]


@pytest.mark.parametrize("ids", [[10.5], [1, 1], [None]])
def test_invalid_snapshot_stops_before_any_identifier_request(tmp_path, ids):
    source = Mock()
    source.query.return_value = pd.DataFrame({"permno": ids})
    with pytest.raises(ValueError, match="PERMNO"):
        wrds.extract_cohort("formation", tmp_path / "formation", source=source)
    assert source.query.call_count == 1
    assert list(tmp_path.iterdir()) == []


def test_provider_failure_leaves_no_extract(tmp_path, membership):
    source = Mock()
    source.query.side_effect = [
        pd.DataFrame({"permno": [1]}),
        OSError("synthetic failure"),
    ]
    with pytest.raises(OSError, match="synthetic failure"):
        wrds.extract_cohort(
            "study", tmp_path / "study", cohort_file=membership, source=source
        )
    assert list(tmp_path.iterdir()) == [membership]


def test_new_output_and_required_inputs_checked_before_wrds(tmp_path, monkeypatch):
    opener = Mock(side_effect=AssertionError("unexpected provider access"))
    monkeypatch.setattr(wrds, "_wrds_source", opener)
    destination = tmp_path / "extract"
    with pytest.raises(SystemExit) as missing:
        wrds.main(["study", str(destination)])
    assert missing.value.code == 2
    destination.mkdir()
    with pytest.raises(FileExistsError):
        wrds.extract_cohort("formation", destination)
    assert list(destination.iterdir()) == []
    opener.assert_not_called()


def test_destination_created_during_request_is_preserved(tmp_path):
    destination = tmp_path / "formation"
    fake = SyntheticSource()

    def query(sql, *, params):
        if sql == wrds.SNAPSHOT_SQL:
            destination.mkdir()
        return fake.query(sql, params=params)

    with pytest.raises(FileExistsError):
        wrds.extract_cohort("formation", destination, source=Mock(query=query))
    assert list(destination.iterdir()) == []
    assert list(tmp_path.iterdir()) == [destination]
