"""Development-only calibration oracles using two frozen, exactly known slopes."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hedging.simulation.methods.gaussian.calibration import (
    CalibrationPeriod,
    CalibrationSettings,
    calibrate_simulator,
)
from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference
from hedging.reference import ReferenceSpecification


DATES = pd.DatetimeIndex(
    [
        "2013-01-25",
        "2013-01-28",
        "2013-01-29",
        "2013-01-30",
        "2013-01-31",
        "2013-02-01",
        "2013-02-04",
    ]
)
ALLOW = PairSelection(
    stock_terminal=True, stock_unknown=True, market_terminal=True, market_unknown=True
)
UPDATES = replace(ALLOW, stock_unknown=False)
PERIOD = CalibrationPeriod(
    initialization_start=DATES[1],
    residual_history_start=DATES[3],
    development_start=DATES[3],
    development_end=DATES[4],
)
SETTINGS = CalibrationSettings(
    window_sessions=3, min_residuals=2, require_month_end_pair=True
)


def make_reference(
    *, outside=0.0, end=DATES[4], clock_end=DATES[-1], late_market=False
):
    days = DATES[DATES <= clock_end]
    clock = TradingCalendar(days, previous_session="2013-01-24")
    x = np.array([outside, -0.05, 0.05, 0.02, 0.04, outside, outside])[: len(days)]
    market = pd.DataFrame(
        {
            "session": days,
            "available_at": days,
            "excess_return": x,
            "status": "observed",
            "is_terminal": False,
        }
    )
    stocks = []
    for security, beta in [(11, 2), (22, 0.5)]:
        error = np.zeros(len(days))
        error[days == DATES[3]] = 0.01 if security == 11 else 0.06
        error[days == DATES[4]] = -0.03 if security == 11 else 0.02
        stock = market.assign(series_id=security, excess_return=beta * x + error)
        stock["is_terminal"] = pd.array([False] * len(days), dtype="boolean")
        stock.loc[stock.session >= DATES[3], "is_terminal"] = pd.NA
        if security == 22:
            stock = stock.loc[stock.session.ne(DATES[4])]
        stocks.append(stock)
    if late_market:
        market.loc[market.session == DATES[2], "available_at"] = DATES[5]
        market["is_terminal"] = market.is_terminal.astype("boolean")
        market.loc[market.session == DATES[4], "is_terminal"] = pd.NA
    history = prepare_observations(
        clock, [11, 22], pd.concat(stocks), market, market_id="proxy"
    )
    return estimate_reference(
        history,
        ReferenceSettings(half_life=2, min_observations=2, shrinkage=0),
        residual_selection=ALLOW,
        update_selection=UPDATES,
        start=DATES[1],
        end=end,
    )


def calibrate(ref, *, settings=SETTINGS, selection=ALLOW, period=PERIOD, **kwargs):
    return calibrate_simulator(
        ref,
        period=period,
        settings=settings,
        selection=selection,
        source_id="synthetic-development-v1",
        artifact_id="synthetic-calibration-v1",
        expected_market_id="proxy",
        **kwargs,
    )


def frozen_reference(**kwargs):
    """Independent fixed-coefficient producer for the calibration numeric oracle.

    Calibration accepts any declared reference method. This fixture freezes
    its exact two-point initial fit; it does not claim current EW readiness.
    """
    reference = make_reference(**kwargs)
    rows = reference.rows.copy()
    ready = rows.update_count.ge(2)
    rows["beta_after"] = rows.series_id.map({11: 2.0, 22: 0.5}).where(ready)
    rows["alpha_after"] = np.where(ready, 0.0, np.nan)
    rows["scale_after"] = np.where(ready, 0.0, np.nan)
    for field in ("alpha", "beta", "scale"):
        rows[field + "_before"] = rows.groupby("series_id")[field + "_after"].shift()
    rows["beta_se_before"] = rows.scale_before
    rows["after_status"] = np.where(ready, "ready", "insufficient_history")
    rows["prior_status"] = np.where(
        rows.beta_before.notna(), "ready", "insufficient_history"
    )
    rows["residual"] = (
        rows.stock_excess - rows.beta_before * rows.market_excess
    ).where(rows.residual_selected)
    rows["residual_status"] = np.select(
        [
            ~rows.paired_return_available,
            ~rows.residual_selected,
            rows.beta_before.isna(),
        ],
        ["unavailable_pair", "excluded_by_rule", "prior_unavailable"],
        default="measured",
    )
    return replace(
        reference,
        rows=rows,
        specification=ReferenceSpecification("fixed-initial-fit-fixture/v1", {}),
    )


def test_same_stock_month_end_pairs_and_one_market_per_close():
    ref = frozen_reference()
    result = calibrate(ref)
    assert result.market_count == result.market_sessions == 2
    assert result.market_sd == pytest.approx(0.02 / np.sqrt(2))
    rows = result.records.set_index("series_id")
    assert rows.session.eq(DATES[4]).all()
    one = rows.loc[11]
    assert one.beta_after == pytest.approx(2)
    assert one.residual_count == 2 and one.sd_usable and one.mad_usable
    assert one.residual_sd == pytest.approx(0.04 / np.sqrt(2))
    assert one.residual_mad == pytest.approx(0.02 / 0.6744897501960817)
    two = rows.loc[22]
    assert two.beta_after == pytest.approx(0.5)
    assert two.residual_count == 1 and not two.sd_usable and pd.isna(two.residual_sd)
    # Changing outside returns on both sides of the allowed history cannot enter calibration.
    other = calibrate(frozen_reference(outside=0.2))
    pd.testing.assert_frame_equal(result.records, other.records)
    assert result.market_sd == other.market_sd


def test_calibration_policy_and_provenance_are_explicit():
    ref = make_reference()
    excluded = calibrate(ref, selection=UPDATES)
    assert excluded.records.residual_count.eq(0).all()
    assert not excluded.records.sd_usable.any()
    assert (
        excluded.market_count == 2
    )  # The market series is independent of stock screens.
    with pytest.raises(ValueError, match="initialization"):
        calibrate(ref, period=replace(PERIOD, initialization_start=DATES[0]))
    with pytest.raises(ValueError, match="cutoff"):
        calibrate(make_reference(end=DATES[5]))
    with pytest.raises(ValueError, match="market"):
        calibrate_simulator(
            ref,
            period=PERIOD,
            settings=SETTINGS,
            selection=ALLOW,
            source_id="fixture",
            artifact_id="fixture-cal",
            expected_market_id="unrelated",
        )


def test_month_end_beta_from_an_independent_reference_requires_numeric_units():
    ref = frozen_reference()
    missing = calibrate(replace(ref, rows=ref.rows.assign(beta_after=np.nan))).records
    assert missing.beta_after.isna().all()
    assert not missing[["sd_usable", "mad_usable"]].any().any()
    for date_value in (pd.Timestamp("2020-01-01"), pd.NaT):
        external = replace(ref, rows=ref.rows.assign(beta_after=date_value))
        with pytest.raises(ValueError):
            calibrate(external)


def test_partial_month_at_end_of_extract_needs_calendar_evidence():
    # Jan 30 is not the market month-end even if the development slice ends there.
    period = replace(
        PERIOD,
        development_start=DATES[2],
        residual_history_start=DATES[2],
        development_end=DATES[3],
    )
    ref = make_reference(end=DATES[3])
    assert calibrate(ref, period=period).records.empty
    # If the exchange clock ends at a non-calendar-month-end, require its next close.
    short = make_reference(end=DATES[3], clock_end=DATES[3])
    with pytest.raises(ValueError, match="next scheduled"):
        calibrate(short, period=period)
    assert calibrate(short, period=period, next_session=DATES[4]).records.empty


def test_market_volatility_respects_development_vintage_and_its_own_exit_flag():
    ref = make_reference(late_market=True)
    period = replace(
        PERIOD, development_start=DATES[2], residual_history_start=DATES[2]
    )
    result = calibrate(ref, period=period)
    # Jan 29, despite a 5% record in the extract, was published only in February.
    # Jan 31 has a verified 4% return and an unknown market exit flag.
    assert (result.market_sessions, result.market_count) == (3, 2)
    assert result.market_sd == pytest.approx(0.02 / np.sqrt(2))
    with pytest.raises(ValueError, match="two varying eligible market returns"):
        calibrate(ref, period=period, selection=replace(ALLOW, market_unknown=False))


def test_reference_handoff_exposes_only_authorized_facts_and_next_clock_label():
    # The Jan 29 quote was first released on Feb 1. A development consumer
    # can know the February session label, but cannot retrieve its release.
    ref = make_reference(late_market=True)
    history = ref.source_history
    assert history.calendar.sessions.equals(DATES[1:5])
    assert history.calendar.previous_session == DATES[0]
    assert history.at_session_closes().interval_start.min() == DATES[0]
    for outside in (DATES[0], DATES[5]):
        with pytest.raises(ValueError, match="Outside"):
            history.at_close(outside)
        with pytest.raises(ValueError, match="Outside"):
            history.market_at_close(outside)
    market = history.market_at_close(DATES[4]).set_index("session")
    assert market.loc[DATES[2], "market_status"] == "absent"
    assert market.at[DATES[3], "market_excess"] == pytest.approx(0.02)
    assert calibrate(ref).next_session == DATES[5]
    with pytest.raises(ValueError, match="disagrees"):
        calibrate(ref, next_session=DATES[6])


def test_month_end_calibration_uses_carried_ew_fit_after_excluded_updates():
    reference = make_reference()
    rows = reference.rows.set_index(["series_id", "session"])
    for date in DATES[3:5]:
        assert rows.loc[(11, date), "update_status"] == "excluded_by_rule"
        assert rows.loc[(11, date), "residual_status"] == "measured"
    anchor = calibrate(reference).records.set_index("series_id").loc[11]
    assert anchor.beta_after == pytest.approx(2)
    assert anchor.residual_count == 2 and anchor.sd_usable and anchor.mad_usable
