from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from hedging.observations import PairSelection, TradingCalendar, prepare_observations


@pytest.fixture
def records():
    stock = pd.DataFrame(
        [
            ("a", 2, 0.0, "observed", 2, False),
            ("a", 6, -1.001, "observed", 9, True),
            ("b", 2, None, "invalid", 2, False),
            ("b", 4, None, "missing", 4, False),
            ("b", 6, None, "non_session", 6, False),
            ("b", 9, None, "unverified_interval", 9, pd.NA),
        ],
        columns=[
            "series_id",
            "session",
            "excess_return",
            "status",
            "available_at",
            "is_terminal",
        ],
    )
    market = pd.DataFrame(
        [(2, 0.01, "observed", 2), (6, 0.0, "observed", 6), (9, 0.02, "observed", 9)],
        columns=["session", "excess_return", "status", "available_at"],
    )
    return stock, market


def make_history(records, ids=("a", "b")):
    return prepare_observations(
        TradingCalendar([2, 4, 6, 9], previous_session=1), ids, *records
    )


def test_input_dataframe_attrs_cannot_expose_supervision_in_observable_views(records):
    private = {"mechanism": "B", "generation_id": "hidden", "dgp_id": "fixture"}
    for frame in records:
        frame.attrs.update(private)
    history = make_history(records)
    for view in (
        history.at_close(6),
        history.market_at_close(6),
        history.at_session_closes(),
    ):
        assert not view.attrs
    assert all(frame.attrs == private for frame in records)


def test_clock_and_expected_keys_survive_suspensions(records):
    history = make_history(records, ids=["a", "b", "never_observed"])
    clock = history.calendar
    assert clock.shift(2, 2) == 6
    assert clock.shift(2, -1) == 1
    assert clock.shift(9, 1) is None
    assert clock.shift(2, -2) is None
    view = history.at_session_closes().set_index(["series_id", "session"])
    assert len(view) == 3 * 4
    assert view.loc["a", "interval_start"].tolist() == [1, 2, 4, 6]
    assert view.loc["never_observed", "stock_status"].tolist() == ["absent"] * 4
    assert view.loc["never_observed", "market_status"].tolist() == [
        "observed",
        "absent",
        "observed",
        "observed",
    ]
    assert view.loc["b", "stock_status"].tolist() == [
        "invalid",
        "missing",
        "non_session",
        "unverified_interval",
    ]
    assert view.loc[("a", 2), "stock_excess"] == 0.0
    assert view.paired_return_available.sum() == 1
    assert not {
        "estimation_eligible",
        "can_trade",
        "model_ready",
        "can_value",
        "mechanism",
        "true_beta",
    }.intersection(view)
    market = history.market_at_close(6)
    assert market.session.tolist() == [2, 4, 6]
    assert len(market) == market.session.nunique()


def test_late_terminal_value_and_availability_do_not_leak(records):
    first = make_history(records)
    early = first.at_close(6)
    stock, market = records
    stock.loc[1, ["excess_return", "is_terminal"]] = [0.9, False]
    market.loc[2, "excess_return"] = -0.8
    second = make_history(records)
    assert_frame_equal(early, second.at_close(6))
    row = early.set_index(["series_id", "session"]).loc[("a", 6)]
    assert row.stock_status == "absent"
    assert pd.isna(row.stock_available_at) and pd.isna(row.is_terminal)
    assert pd.isna(row.stock_excess)
    late = first.at_close(9).set_index(["series_id", "session"]).loc[("a", 6)]
    assert late.is_terminal and late.stock_excess == -1.001
    assert late.stock_available_at == 9
    assert late.paired_return_available
    assert_frame_equal(first.at_close(6), early)
    same_day = first.at_session_closes()
    for session, rows in same_day.groupby("session"):
        expected = first.at_close(session).query("session == @session")
        assert_frame_equal(rows.reset_index(drop=True), expected.reset_index(drop=True))


def test_market_can_be_late_independently_and_inputs_are_snapshots(records):
    stock, market = records
    market.loc[0, "available_at"] = 4
    history = make_history(records)
    stock.loc[0, "excess_return"] = 0.4
    row = history.at_close(2).iloc[0]
    assert row.stock_status == "observed" and row.market_status == "absent"
    assert not row.paired_return_available
    later = history.at_close(4).iloc[0]
    assert later.paired_return_available and later.stock_excess == 0
    assert history.market_at_close(2).iloc[0].market_status == "absent"


def test_date_and_integer_clocks_use_identical_interval_semantics(records):
    dates = dict(
        zip(
            [1, 2, 4, 6, 9],
            pd.to_datetime(
                ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"]
            ),
            strict=True,
        )
    )
    stock, market = [f.copy() for f in records]
    for frame in (stock, market):
        for field in ("session", "available_at"):
            frame[field] = frame[field].map(dates)
    clock = TradingCalendar(list(dates.values())[1:], previous_session=dates[1])
    assert clock.shift("2020-01-03", 1) == dates[4]
    dated = prepare_observations(clock, ["a", "b"], stock, market).at_session_closes()
    ordinal = make_history(records).at_session_closes()
    for name in (
        "session",
        "interval_start",
        "market_available_at",
        "stock_available_at",
    ):
        ordinal[name] = ordinal[name].map(dates)
    assert_frame_equal(ordinal, dated)


@pytest.mark.parametrize(
    "labels",
    [
        [],
        [2, 2],
        [4, 2],
        [0.5],
        [True],
        ["bad"],
        ["NaT"],
        ["2020-01-02T00:01"],
        ["2020-01-02T00:00Z"],
    ],
)
def test_reject_invalid_clock(labels):
    with pytest.raises((ValueError, TypeError)):
        TradingCalendar(labels)


def test_clock_membership_and_missing_predecessor(records):
    with pytest.raises(ValueError):
        TradingCalendar([2, 4], previous_session=2)
    c = TradingCalendar([2, 4, 6, 9])
    with pytest.raises(ValueError):
        c.shift(3, 1)
    with pytest.raises(ValueError):
        c.shift(2, True)
    assert c.shift(2, -1) is None
    assert pd.isna(
        prepare_observations(c, ["a", "b"], *records).at_close(2).iloc[0].interval_start
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("series_id", "other"),
        ("excess_return", np.inf),
        ("excess_return", np.nan),
        ("session", 5),
        ("session", None),
        ("available_at", 1),
        ("available_at", 3),
        ("status", "hidden_label"),
        ("status", "invalid"),
        ("is_terminal", "False"),
    ],
)
def test_invalid_stock_facts_fail(records, field, value):
    stock, market = records
    stock[field] = stock[field].astype(object)
    stock.loc[0, field] = value
    with pytest.raises((TypeError, ValueError)):
        make_history((stock, market))


def test_reject_true_labels_duplicate_keys_and_observations_after_exit(records):
    stock, market = records
    for bad in (
        stock.assign(true_beta=1.0),
        stock.assign(family_id="F"),
        pd.concat([stock, stock.iloc[:1]]),
    ):
        with pytest.raises(ValueError):
            make_history((bad, market))
    for terminal_flags in ([True, True], [True, False]):
        stock.loc[[0, 1], "is_terminal"] = terminal_flags
        with pytest.raises(ValueError, match="terminal"):
            make_history(records)
    for ids in (["a", "a"], [], [False], [None], [1, "b"]):
        with pytest.raises(ValueError):
            make_history(records, ids=ids)


def test_unreleased_only_is_identical_to_no_records_and_unknown_terminal(records):
    stock, market = records
    stock = stock.iloc[:1].copy()
    market = market.iloc[:1].copy()
    delayed = make_history(
        (stock.assign(available_at=12), market.assign(available_at=12))
    )
    empty = make_history((stock.iloc[:0], market.iloc[:0]))
    assert_frame_equal(delayed.at_close(9), empty.at_close(9))
    unknown = (
        make_history((stock.assign(is_terminal=pd.NA), market)).at_close(2).iloc[0]
    )
    assert unknown.stock_status == "observed" and pd.isna(unknown.is_terminal)
    assert unknown.paired_return_available


def test_first_interval_needs_an_identifiable_predecessor(records):
    stock, market = records
    stock["series_id"] = stock.series_id.map({"a": 101, "b": 203}).astype(object)
    history = prepare_observations(
        TradingCalendar(pd.Index([2, 4, 6, 9], dtype=object)),
        pd.Series([101, 203], dtype=object),
        stock,
        market,
    )
    row = history.at_close(2).iloc[0]
    assert row.stock_status == row.market_status == "unverified_interval"
    assert pd.isna(row.stock_excess) and pd.isna(row.market_excess)
    assert not row.paired_return_available


def test_market_exit_preserves_the_observable_return_pair(records):
    stock, market = (frame.iloc[:1] for frame in records)
    history = make_history((stock, market.assign(is_terminal=True)))
    row = history.at_close(2).iloc[0]
    assert row.market_is_terminal and row.paired_return_available
    assert row.market_status == "observed" and row.market_excess == 0.01
    stock, market = records
    with pytest.raises(ValueError, match="terminal"):
        make_history((stock, market.assign(is_terminal=[True, False, False])))


@pytest.mark.parametrize(
    ("market_flag", "residual_ids", "update_ids", "formation_ids"),
    [
        (False, ["regular", "exit"], ["regular", "unknown"], ["regular", "exit"]),
        (True, ["regular", "exit"], ["regular", "unknown"], []),
        (pd.NA, [], ["regular", "unknown"], ["regular", "exit"]),
    ],
)
def test_selected_pairs_depend_on_both_legs_and_their_use(
    records, market_flag, residual_ids, update_ids, formation_ids
):
    stock = pd.DataFrame(
        [
            ("regular", 2, 0.0, "observed", 2, False),
            ("exit", 2, -1.001, "observed", 2, True),
            ("unknown", 2, 0.02, "observed", 2, pd.NA),
            ("missing", 2, None, "missing", 2, True),
        ],
        columns=records[0].columns,
    )
    market = records[1].iloc[:1].assign(is_terminal=market_flag)
    ids = ["regular", "exit", "unknown", "missing", "absent"]
    rows = make_history((stock, market), ids=ids).at_close(2).set_index("series_id")
    original = rows.copy()
    assert rows.paired_return_available.tolist() == [True, True, True, False, False]

    residual = PairSelection(
        stock_terminal=True,
        stock_unknown=False,
        market_terminal=True,
        market_unknown=False,
    )
    update = PairSelection(
        stock_terminal=False,
        stock_unknown=True,
        market_terminal=True,
        market_unknown=True,
    )
    formation = PairSelection(
        stock_terminal=True,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=True,
    )
    for selection, expected in (
        (residual, residual_ids),
        (update, update_ids),
        (formation, formation_ids),
    ):
        included = selection.mask(rows)
        assert included.index.equals(rows.index) and not included.isna().any()
        assert rows.index[included].tolist() == expected
    assert_frame_equal(rows, original)


def test_pair_selection_requires_explicit_boolean_decisions():
    settings = dict(
        stock_terminal=False,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=False,
    )
    for field in settings:
        incomplete = settings.copy()
        del incomplete[field]
        with pytest.raises(TypeError):
            PairSelection(**incomplete)
        with pytest.raises((TypeError, ValueError)):
            PairSelection(**{**settings, field: "False"})


def test_real_numeric_scalars_are_not_coerced_from_flags_or_complex_values(records):
    stock, market = records
    stock["excess_return"] = stock.excess_return.astype(object)
    for value in (True, 1 + 2j, pd.Timestamp("2020-01-01"), "0.01"):
        stock.loc[0, "excess_return"] = value
        with pytest.raises(ValueError, match="real numbers"):
            make_history(records)
    stock.loc[0, "excess_return"] = Decimal("0.01")
    assert make_history(records).at_close(2).iloc[0].stock_excess == 0.01
