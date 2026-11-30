"""Executable M1 dependency boundaries and cross-source contract examples."""

import ast
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from hedging.cohort_io import SPY_PERMNO
from hedging.observations import TradingCalendar, prepare_observations
from hedging.panel import load_study_observations, prepare_ciz_observations


def _imports(path, package):
    """Resolve both 'from . import name' and 'from .name import symbol'."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = importlib.util.resolve_name(
                "." * node.level + (node.module or ""), package
            )
            for alias in node.names:
                yield f"{module}.{alias.name}"


def test_preparation_dependencies_point_toward_shared_contracts():
    src = Path(__file__).resolve().parents[1] / "src"
    edges = {
        "observations": set(),
        "ciz": set(),
        "cohort_io": set(),
        "panel": {"observations", "ciz", "cohort_io"},
        "universe": {"observations", "ciz", "cohort_io"},
        "wrds_cohort": {"cohort_io"},
    }
    for module, allowed in edges.items():
        for dep in _imports(src / "hedging" / f"{module}.py", "hedging"):
            parts = dep.split(".")
            if parts[0] == "hedging":
                assert len(parts) > 1 and parts[1] in allowed, (module, dep)
            if parts[0] in {
                "finance_data",
                "wrds",
                "lseg",
                "databento",
                "psycopg2",
                "sqlalchemy",
            }:
                assert module == "wrds_cohort" and parts[0] == "finance_data", (
                    module,
                    dep,
                )
    for path in (src / "finance_data").rglob("*.py"):
        assert all(
            dep.split(".")[0] != "hedging" for dep in _imports(path, "finance_data")
        )


def test_equivalent_real_and_synthetic_paths_with_a_suspension_and_exit():
    dates = pd.to_datetime(
        [
            "2014-01-02",
            "2014-01-03",
            "2014-01-06",
            "2014-01-07",
            "2014-01-08",
            "2014-01-09",
        ]
    )
    clock = TradingCalendar(dates[1:], previous_session=dates[0])
    rows = []
    for i, total_market in enumerate((0.015, -0.01, 0.0, 0.02, 0.03), start=1):
        flag = None if i == 4 else "N"
        rows.append((SPY_PERMNO, dates[i], dates[i - 1], total_market, flag))
    rows.extend(
        [
            (101, dates[1], dates[0], 0.06, "N"),
            (101, dates[3], dates[2], 0.04, None),
            (101, dates[4], dates[3], -0.01, "N"),
            (101, dates[5], dates[4], -1.0, "Y"),
        ]
    )
    raw = pd.DataFrame(
        rows, columns=["permno", "dlycaldt", "dlyprevdt", "dlyret", "dlydelflg"]
    ).assign(
        dlyprcflg="TR",
        conditionaltype="RW",
        tradingstatusflg="A",
        dlyretmissflg="NA",
        dlyretdurflg="D1",
        dlyvol=100,
    )
    rf = pd.DataFrame({"date": dates[1:], "rf": 0.1})  # percentage points
    real = prepare_ciz_observations(
        raw, rf, [101], market_id=SPY_PERMNO, calendar=clock, rf_unit="percent"
    )
    stock = pd.DataFrame(
        {
            "series_id": 101,
            "session": dates[[1, 3, 4, 5]],
            "excess_return": [0.059, 0.039, -0.011, -1.001],
            "status": "observed",
            "available_at": dates[[1, 3, 4, 5]],
            "is_terminal": [False, pd.NA, False, True],
        }
    )
    market = pd.DataFrame(
        {
            "session": dates[1:],
            "excess_return": [0.014, -0.011, -0.001, 0.019, 0.029],
            "status": "observed",
            "available_at": dates[1:],
            "is_terminal": [False, False, False, pd.NA, False],
        }
    )
    synthetic = prepare_observations(clock, [101], stock, market)
    for close in clock.sessions:
        assert_frame_equal(real.history.at_close(close), synthetic.at_close(close))
    assert_frame_equal(real.history.at_session_closes(), synthetic.at_session_closes())
    assert clock.shift(dates[1], 2) == dates[3]
    observed = real.history.at_session_closes().set_index("session")
    facts = real.market_facts.set_index("session")
    assert pd.isna(facts.loc[dates[2], "stock_can_trade"])
    for session, unknown, known, exit_flag, total, excess in [
        (dates[3], "stock", "market", "is_terminal", 0.04, 0.039),
        (dates[4], "market", "stock", "market_is_terminal", 0.02, 0.019),
    ]:
        assert pd.isna(observed.loc[session, exit_flag])
        assert observed.loc[session, f"{unknown}_status"] == "observed"
        assert observed.loc[session, f"{unknown}_excess"] == pytest.approx(excess)
        assert pd.isna(facts.loc[session, f"{unknown}_can_trade"])
        assert facts.loc[session, f"{known}_can_trade"]
        assert facts.loc[session, f"{unknown}_total_return"] == pytest.approx(total)
        assert facts.loc[session, f"{unknown}_return_valuation_available"]
    assert facts.loc[dates[5], "stock_return_valuation_available"]
    assert not facts.loc[dates[5], "stock_can_trade"]
    assert not facts.share_valuation_available.any()
    assert observed.paired_return_available.tolist() == [
        True,
        False,
        True,
        True,
        True,
    ]
    # A different simulated market realization has its own history on this clock.
    other = prepare_observations(clock, [101], stock, market.assign(excess_return=0.02))
    assert other.market_at_close(dates[1]).market_excess.item() == 0.02
    assert synthetic.market_at_close(dates[1]).market_excess.item() == 0.014


@pytest.fixture
def saved_study(tmp_path):
    members = pd.DataFrame({"permno": range(500, 0, -1)})
    members.to_parquet(tmp_path / "cohort.parquet")
    manifest = {
        "date_bounds": ["2014-01-02", "2014-01-08"],
        "inclusive_end": False,
        "spy_permno": SPY_PERMNO,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dates = pd.to_datetime(["2014-01-02", "2014-01-03", "2014-01-06"])
    daily = pd.DataFrame(
        {
            "permno": [1, SPY_PERMNO, 1, 2],
            "dlycaldt": dates[[1, 1, 2, 0]],
            "dlyprevdt": [dates[0], dates[0], dates[0], pd.Timestamp("2013-12-31")],
            "dlyret": [0.06, 0.03, 0.99, 0.06],
            "dlyprcflg": "TR",
            "conditionaltype": "RW",
            "tradingstatusflg": "A",
            "dlyretmissflg": "NA",
            "dlyretdurflg": "D1",
            "dlyvol": 10,
            "dlydelflg": ["N", "N", "N", "Y"],
        }
    )
    factors = pd.DataFrame({"date": dates[1:], "rf": [0.001, float("inf")]})
    folder = tmp_path / "daily"
    folder.mkdir()
    daily.to_parquet(folder / "part.parquet", index=False)
    factors.to_parquet(tmp_path / "factors.parquet", index=False)
    return tmp_path


@pytest.mark.parametrize("date32", [False, True])
def test_offline_saved_study_slices_rows_and_retains_earlier_exits(saved_study, date32):
    folder = saved_study / "daily"
    dates = pd.to_datetime(["2014-01-02", "2014-01-03"])
    clock = TradingCalendar(dates[1:], previous_session=dates[0])
    if date32:
        for field, path in [
            ("dlycaldt", folder / "part.parquet"),
            ("date", saved_study / "factors.parquet"),
        ]:
            output = pd.read_parquet(path)
            output[field] = output[field].dt.date
            output.to_parquet(path, index=False)
    prepared = load_study_observations(saved_study, calendar=clock, rf_unit="decimal")
    view = prepared.history.at_session_closes()
    assert view.series_id.tolist() == list(range(500, 0, -1))
    assert view.session.eq(dates[1]).all() and view.paired_return_available.sum() == 1
    assert view.iloc[-1].stock_excess == pytest.approx(0.059)
    assert len(prepared.history.market_at_close(dates[1])) == 1

    facts = prepared.market_facts.set_index("series_id")
    assert not facts.loc[2, "stock_can_trade"] and pd.isna(
        facts.loc[3, "stock_can_trade"]
    )
    assert pd.isna(facts.loc[2, "stock_total_return"])
    daily = pd.read_parquet(folder)
    daily.loc[daily.permno.eq(2), "permno"] = 1
    daily.to_parquet(folder / "part.parquet", index=False)
    with pytest.raises(ValueError, match="after delisting"):
        load_study_observations(saved_study, calendar=clock, rf_unit="decimal")


@pytest.mark.parametrize("inclusive_end", [False, True])
def test_saved_calendar_is_bounded_by_acquisition_not_by_observed_rows(
    saved_study, inclusive_end
):
    manifest_path = saved_study / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["inclusive_end"] = inclusive_end
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def load(sessions, previous=None):
        clock = TradingCalendar(pd.to_datetime(sessions), previous_session=previous)
        return load_study_observations(saved_study, calendar=clock, rf_unit="decimal")

    # The predecessor may predate acquisition. The first ending close is covered.
    first = load(["2014-01-02"], previous="2013-12-31")
    first_facts = first.market_facts.set_index("series_id")
    assert first_facts.loc[2, "stock_total_return"] == pytest.approx(0.06)
    # Both legs have no source row on the last covered day.
    last = "2014-01-08" if inclusive_end else "2014-01-07"
    absent = load([last]).history.at_session_closes()
    assert len(absent) == 500
    assert (
        absent.stock_status.eq("absent").all()
        and absent.market_status.eq("absent").all()
    )

    after = "2014-01-09" if inclusive_end else "2014-01-08"
    for outside in (["2013-12-31", "2014-01-02"], [last, after]):
        with pytest.raises(ValueError):
            load(outside)


def test_saved_study_requires_declared_bounds_even_on_an_observed_session(saved_study):
    manifest_path = saved_study / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["date_bounds"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    # Both the stock and SPY have rows at this close.
    clock = TradingCalendar(["2014-01-03"], previous_session="2014-01-02")
    with pytest.raises(ValueError):
        load_study_observations(saved_study, calendar=clock, rf_unit="decimal")
