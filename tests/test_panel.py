import numpy as np
import pandas as pd
import pytest

from hedging.real_data.ciz import ciz_return_status
from hedging.observations import TradingCalendar
from hedging.real_data import prepare_ciz_observations
from hedging.real_data.panel import prepare_panel


SPY = 84398
DATES = pd.to_datetime(
    ["2020-07-02", "2020-07-06", "2020-07-07", "2020-07-08", "2020-07-09", "2020-07-10"]
)
PRIOR = pd.Timestamp("2020-07-01")


def ciz_row(permno, session, total_return, **flags):
    return {
        "permno": permno,
        "dlycaldt": DATES[session],
        "dlyprevdt": PRIOR if session == 0 else DATES[session - 1],
        "dlyret": total_return,
        "dlyretmissflg": "NA",
        "dlyretdurflg": "D1",
        "dlydelflg": "N",
        "dlyvol": 20,
        "dlyprcflg": "TR",
        "conditionaltype": "RW",
        "tradingstatusflg": "A",
        **flags,
    }


@pytest.fixture
def inputs():
    rows = [
        ciz_row(SPY, day, 0.01, dlyvol=0 if day == 1 else 50) for day in (0, 1, 2, 4, 5)
    ]
    rows.extend(
        [
            ciz_row(101, 0, 0.03),
            ciz_row(101, 2, 0.12, dlyprevdt=DATES[0], dlyretdurflg="P1"),
            ciz_row(101, 3, 0.04),
            ciz_row(101, 4, -1, dlydelflg="Y"),
            ciz_row(102, 0, 0.02, dlyvol=None),
            ciz_row(102, 1, 0.05),
            ciz_row(102, 2, np.nan),
            ciz_row(102, 3, 0.02, dlyretmissflg="MV"),
            ciz_row(102, 4, -1.001),
            ciz_row(102, 5, -0.4, dlydelflg="Y", dlyretdurflg="DD"),
        ]
    )
    daily = pd.DataFrame(rows).sample(frac=1, random_state=4)
    factors = pd.DataFrame({"date": DATES, "rf": 0.001})
    return daily, factors


def prepare(daily, factors, *, ids=(101, 102), previous=PRIOR, rf_unit="decimal"):
    return prepare_ciz_observations(
        daily,
        factors,
        ids,
        market_id=SPY,
        calendar=TradingCalendar(DATES, previous_session=previous),
        rf_unit=rf_unit,
    )


def test_session_panel_distinguishes_absence_invalidity_and_terminal_payoff(inputs):
    prepared = prepare(*inputs)
    obs = prepared.history.at_session_closes().set_index(["series_id", "session"])
    assert len(obs) == 2 * len(DATES)
    assert obs.index.is_unique
    assert obs.loc[(101, DATES[0]), "stock_excess"] == pytest.approx(0.029)
    assert obs.loc[(101, DATES[0]), "market_excess"] == pytest.approx(0.009)
    assert obs.loc[(102, DATES[1]), "interval_start"] == DATES[0]
    assert obs.loc[(102, DATES[1]), "stock_available_at"] == DATES[1]
    assert obs.loc[101, "stock_status"].tolist() == [
        "observed",
        "absent",
        "non_session",
        "observed",
        "observed",
        "absent",
    ]
    assert obs.loc[102, "stock_status"].tolist() == [
        "observed",
        "observed",
        "missing",
        "missing",
        "invalid",
        "unverified_interval",
    ]
    assert obs.loc[101, "market_status"].tolist() == [
        "observed",
        "observed",
        "observed",
        "absent",
        "observed",
        "observed",
    ]
    assert obs.index[obs.paired_return_available].tolist() == [
        (101, DATES[0]),
        (101, DATES[4]),
        (102, DATES[0]),
        (102, DATES[1]),
    ]
    assert obs.loc[(101, DATES[4]), "is_terminal"]
    assert obs.loc[(101, DATES[4]), "stock_excess"] == pytest.approx(-1.001)
    assert pd.isna(obs.loc[(102, DATES[5]), "stock_excess"])
    assert prepared.history.market_at_close(DATES[-1]).shape[0] == len(DATES)


def test_trading_screen_is_separate_from_return_and_share_valuation(inputs):
    facts = prepare(*inputs).market_facts.set_index(["series_id", "session"])
    assert pd.isna(facts.loc[(101, DATES[1]), "stock_can_trade"])
    assert pd.isna(facts.loc[(102, DATES[0]), "stock_can_trade"])
    assert facts.loc[(102, DATES[1]), "stock_can_trade"]
    assert not facts.loc[(102, DATES[1]), "market_can_trade"]
    assert facts.loc[(102, DATES[1]), "market_return_valuation_available"]
    assert pd.isna(facts.loc[(101, DATES[3]), "market_can_trade"])
    assert facts.loc[(101, DATES[3]), "stock_return_valuation_available"]
    assert not facts.loc[(101, DATES[3]), "market_return_valuation_available"]
    assert not facts.loc[(101, DATES[4]), "stock_can_trade"]
    assert facts.loc[(101, DATES[4]), "stock_total_return"] == -1
    assert not facts.loc[(101, DATES[5]), "stock_can_trade"]
    assert not facts.loc[(102, DATES[5]), "stock_return_valuation_available"]
    assert pd.isna(facts.loc[(102, DATES[5]), "stock_total_return"])
    assert not facts["share_valuation_available"].any()


def test_units_and_risk_free_date_alignment(inputs):
    daily, factors = inputs
    decimal = prepare(daily, factors)
    percent = prepare(daily, factors.assign(rf=factors.rf * 100), rf_unit="percent")
    pd.testing.assert_frame_equal(
        decimal.history.at_session_closes(), percent.history.at_session_closes()
    )
    with pytest.raises(ValueError, match="rf_unit"):
        prepare(daily, factors, rf_unit="infer")
    result = prepare(daily, factors.iloc[1:])
    first = result.history.at_close(DATES[0])
    assert (
        first["stock_status"].eq("missing").all()
        and first["market_status"].eq("missing").all()
    )
    assert first["stock_excess"].isna().all() and first["market_excess"].isna().all()
    facts = result.market_facts.loc[result.market_facts.session.eq(DATES[0])]
    assert (
        facts.stock_return_valuation_available.all()
        and facts.market_return_valuation_available.all()
    )
    with pytest.raises(ValueError, match="Risk-free dates"):
        prepare(daily, pd.concat([factors, factors.iloc[[0]]]))
    with pytest.raises(ValueError, match="Risk-free returns"):
        prepare(daily, factors.assign(rf=np.inf))


def test_first_interval_and_strict_flag_interpretation(inputs):
    first = prepare(*inputs, previous=None).history.at_close(DATES[0])
    assert first.stock_status.eq("unverified_interval").all()
    assert first.market_status.eq("unverified_interval").all()
    cases = [
        *[
            (flag, DATES[0], "NA", "observed")
            for flag in ("D1", "D2", "D3", "D4", "DU")
        ],
        ("other", DATES[0], "NA", "unverified_interval"),
        ("D1", PRIOR, "NA", "non_session"),
        ("P1", DATES[0], "NA", "non_session"),
        ("DD", DATES[0], "NA", "unverified_interval"),
        (None, DATES[0], "NA", "unverified_interval"),
        ("D1", pd.NaT, "NA", "unverified_interval"),
        ("D1", DATES[0], "MV", "missing"),
        ("D1", DATES[0], None, "invalid"),
    ]
    previous = pd.Series([DATES[0]], index=[DATES[1]])
    for terminal in ("N", "Y"):
        rows = pd.DataFrame(
            [
                ciz_row(
                    i + 100,
                    1,
                    -0.9,
                    dlyretdurflg=duration,
                    dlyprevdt=start,
                    dlyretmissflg=miss,
                    dlydelflg=terminal,
                )
                for i, (duration, start, miss, _) in enumerate(cases)
            ]
        )
        assert ciz_return_status(rows, previous).tolist() == [
            case[-1] for case in cases
        ]


def test_no_row_is_inferred_for_a_missing_security_or_spy(inputs):
    daily, factors = inputs
    result = prepare(daily.iloc[0:0], factors)
    obs = result.history.at_session_closes()
    assert obs.stock_status.eq("absent").all() and obs.market_status.eq("absent").all()
    assert result.market_facts.stock_can_trade.isna().all()
    assert result.market_facts.market_can_trade.isna().all()


def test_missing_trade_price_leaves_verified_market_payoff_available(inputs):
    daily, factors = inputs
    market = daily.permno.eq(SPY) & daily.dlycaldt.eq(DATES[0])
    daily.loc[market, "dlyprcflg"] = None
    result = prepare(daily, factors)
    row = result.history.at_close(DATES[0]).set_index("series_id").loc[101]
    assert row.paired_return_available and row.market_excess == pytest.approx(0.009)
    facts = result.market_facts.set_index(["series_id", "session"]).loc[(101, DATES[0])]
    assert pd.isna(facts.market_can_trade) and facts.market_return_valuation_available


def test_ciz_retains_the_requested_market_identity_and_its_own_returns(inputs):
    daily, factors = inputs
    substitute = 12345
    alternate = daily.loc[daily.permno.eq(SPY)].assign(permno=substitute, dlyret=-0.02)
    prepared = prepare_ciz_observations(
        pd.concat([daily, alternate], ignore_index=True),
        factors,
        [101, 102],
        market_id=substitute,
        calendar=TradingCalendar(DATES, previous_session=PRIOR),
        rf_unit="decimal",
    )
    assert prepared.history.market_id == substitute
    row = prepared.history.market_at_close(DATES[0]).iloc[0]
    assert row.market_excess == pytest.approx(-0.021)


def test_rejects_contradictory_identity_and_session_data(inputs):
    daily, factors = inputs
    for ids in ([101, "101"], [101, SPY], [True], [101.2]):
        with pytest.raises(ValueError, match="PERMNO|cohort"):
            prepare(daily, factors, ids=ids)
    with pytest.raises(ValueError, match="duplicate"):
        prepare(pd.concat([daily, daily.iloc[[0]]]), factors)
    with pytest.raises(ValueError, match="after delisting"):
        prepare(pd.concat([daily, pd.DataFrame([ciz_row(101, 5, 0.1)])]), factors)
    for invalid_date in (
        pd.Timestamp("2020-07-03"),
        pd.Timestamp("2020-07-06 12:00"),
        0,
    ):
        malformed = daily.iloc[[0]].assign(dlycaldt=invalid_date)
        with pytest.raises(ValueError, match="date"):
            prepare(malformed, factors)


def test_pilot_view_retains_legacy_mode_without_certifying_its_intervals(inputs):
    daily, factors = inputs
    unknown_exit = daily.permno.eq(101) & daily.dlycaldt.eq(DATES[3])
    daily.loc[unknown_exit, "dlydelflg"] = None
    pilot = prepare_panel(daily, factors, [101, 102], market_id=SPY).set_index(
        ["permno", "date"]
    )
    assert pilot.index.is_unique and len(pilot) == 2 * len(DATES)
    assert pd.isna(pilot.loc[(101, DATES[0]), "stock_excess"])
    assert pd.isna(pilot.loc[(101, DATES[3]), "stock_excess"])
    assert pilot.loc[(102, DATES[1]), "stock_excess"] == pytest.approx(0.049)
    assert not pilot.loc[(102, DATES[1]), "can_trade"]
    assert pilot.loc[(102, DATES[5]), "is_delisted"] and pd.isna(
        pilot.loc[(102, DATES[5]), "stock_excess"]
    )
    complete = pd.concat(
        [daily, pd.DataFrame([ciz_row(SPY, 3, 0.01)])], ignore_index=True
    )
    legacy = complete.drop(
        columns=[
            "dlyretdurflg",
            "dlyretmissflg",
            "dlyprevdt",
            "conditionaltype",
            "dlyprcflg",
        ]
    )
    old = prepare_panel(legacy, factors, [101], market_id=SPY, legacy_cache=True)
    assert old.loc[old["date"].eq(DATES[0]), "stock_excess"].item() == pytest.approx(
        0.029
    )
    with pytest.raises((ValueError, KeyError), match="dlyprevdt"):
        prepare(legacy, factors)


@pytest.mark.parametrize("field", ["rf", "dlyret", "dlyvol"])
@pytest.mark.parametrize(
    "bad", [True, 1 + 0.2j, pd.Timestamp("2020-07-02"), np.timedelta64(3, "D")]
)
def test_returns_and_volume_reject_non_real_types(inputs, field, bad):
    daily, factors = inputs
    source = factors if field == "rf" else daily
    # Mixed object columns occur in CSV-derived or hand-built extracts.
    source[field] = source[field].astype(object)
    source.loc[source.index[0], field] = bad
    with pytest.raises(ValueError, match=field):
        prepare(daily, factors)


def test_terminal_spy_return_preserves_the_pair_and_prohibits_a_trade(inputs):
    daily, factors = inputs
    final = daily["dlycaldt"].eq(DATES[-1])
    daily.loc[final & daily.permno.eq(SPY), "dlydelflg"] = "Y"
    daily.loc[final & daily.permno.eq(102), ["dlydelflg", "dlyretdurflg"]] = ["N", "D1"]
    result = prepare(daily, factors)
    obs = (
        result.history.at_session_closes()
        .set_index(["series_id", "session"])
        .loc[(102, DATES[-1])]
    )
    assert obs.stock_status == "observed" and not obs.is_terminal
    assert obs.market_status == "observed" and obs.market_is_terminal
    assert obs.paired_return_available
    assert obs.market_excess == pytest.approx(0.009)
    facts = result.market_facts.set_index(["series_id", "session"]).loc[
        (102, DATES[-1])
    ]
    assert facts.stock_can_trade and not facts.market_can_trade
    assert facts.market_total_return == pytest.approx(0.01)
    assert facts.market_return_valuation_available
