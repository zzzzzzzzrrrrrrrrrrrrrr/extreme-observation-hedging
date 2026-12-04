"""Hand-aligned supervision on irregular closes and related mechanism paths."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from hedging.domain import TradingCalendar
from hedging.features import FEATURE_COLUMNS
from hedging.samples import (
    SamplePlan,
    assign_family_splits,
    build_samples,
    verify_sample_delivery,
)


def _paths():
    sessions = [10, 11, 14, 17, 19, 21, 24, 30]
    clock = TradingCalendar(sessions, previous_session=9)
    keys = pd.MultiIndex.from_product(
        [["p1", "p2", "p3"], sessions], names=["series_id", "session"]
    ).to_frame(index=False)
    x = keys.copy()
    for name in FEATURE_COLUMNS:
        x[name] = (
            pd.array([False] * len(x), dtype="boolean") if name == "is_extreme" else 0.0
        )
    x["beta_before"] = 0.7
    x.loc[x["session"].eq(11), "beta_before"] = np.nan
    # A missing stock observation leaves a feature row on this market close.
    x.loc[x["session"].eq(14), "standardized_residual"] = np.nan
    y = keys.assign(
        family_id=keys.series_id.map({"p1": "F", "p2": "F", "p3": "G"}),
        mechanism=keys.series_id.map({"p1": "N", "p2": "B", "p3": "O"}),
        true_beta=np.repeat([1.0, 2.0, 3.0], len(sessions)) + np.tile(np.arange(8), 3),
        shock_start=False,
    )
    x.attrs["feature_spec_id"] = "test-v1"
    for frame in (x, y):
        frame.attrs.update(
            generation_id="fixture-v1", dgp_id="fixture", dgp_version="v1"
        )
    return x, y, clock


def _plan(clock, *, short_p3=None, roles=None):
    sessions = clock.sessions
    manifest = pd.DataFrame(
        {
            "series_id": ["p1", "p2", "p3"],
            "family_id": ["F", "F", "G"],
            "mechanism": ["N", "B", "O"],
            "first_session": sessions[0],
            "first_signal_session": sessions[0],
            "last_session": [
                sessions[-1],
                sessions[-1],
                sessions[-1] if short_p3 is None else short_p3,
            ],
            "generation_id": "fixture-v1",
            "clock_id": clock.clock_id,
            "dgp_id": "fixture",
            "dgp_version": "v1",
            "innovation_group_id": ["draw-f", "draw-f", "draw-g"],
        }
    )
    return SamplePlan(
        manifest,
        family_splits=roles or {"F": "training", "G": "final_evaluation"},
        calendars=[clock],
    )


def _sample(x, y, clock, *, first=11, last=19, cutoff=21, plan=None, path_ids=None):
    return build_samples(
        x,
        y,
        clock,
        reference=x,
        feature_columns=FEATURE_COLUMNS,
        plan=plan or _plan(clock),
        path_ids=path_ids,
        first_signal=first,
        last_signal=last,
        last_target=cutoff,
    )


def test_horizons_use_the_same_path_and_market_clock_even_with_missing_features():
    x, y, clock = _paths()
    batch = _sample(x.iloc[::-1], y.sample(frac=1, random_state=1), clock)
    got = batch.targets.set_index(["series_id", "session"])
    # Close 11 -> 17 at h=2, 19 at h=3. These target levels belong to
    # different underlying paths despite the shared market/noise family.
    cols = ["target_session_2", "future_beta_2", "target_session_3", "future_beta_3"]
    assert got.loc[("p1", 11), cols].tolist() == [17, 4.0, 19, 5.0]
    assert got.loc[("p2", 11), cols].tolist() == [17, 5.0, 19, 6.0]
    assert pd.isna(got.loc[("p1", 11), "beta_before"])
    assert not got.loc[("p1", 11), "reference_available"]
    assert got.loc[("p1", 11), "beta_available_2"]
    assert got.loc[("p1", 14), cols].tolist() == [19, 5.0, 21, 6.0]
    assert got.loc[("p2", 14), "mechanism"] == "B"  # A quiet B date.
    assert got.loc[("p1", 14), "beta_before"] == 0.7
    assert got.groupby("family_id").split.unique().apply(list).to_dict() == {
        "F": ["training"],
        "G": ["final_evaluation"],
    }
    assert set(got.index.get_level_values("session")) == {11, 14, 17, 19}
    assert_frame_equal(
        batch.features[["series_id", "session"]],
        batch.targets[["series_id", "session"]],
    )
    assert_frame_equal(
        batch.features,
        _sample(x, y.assign(true_beta=-123.0, shock_start=True), clock).features,
    )


def test_bounds_path_end_and_unknown_beta_have_distinct_eligibility():
    x, y, clock = _paths()
    y.loc[y.series_id.eq("p2") & y.session.eq(19), "true_beta"] = np.nan
    # p3 ends at 19; the global clock and the other paths continue.
    y = y.loc[~(y.series_id.eq("p3") & y.session.gt(19))]
    x = x.loc[~(x.series_id.eq("p3") & x.session.gt(19))]
    plan = _plan(clock, short_p3=19)
    batch = _sample(x, y, clock, plan=plan)
    t = batch.targets.set_index(["series_id", "session"])
    assert t.loc[("p2", 14), ["target_status_2", "target_status_3"]].tolist() == [
        "missing_beta",
        "available",
    ]
    assert t.loc[("p3", 17), "target_status_2"] == "outside_path"
    row = t.loc[("p1", 17)]
    assert (row.target_session_2, row.target_session_3) == (21, 24)
    assert row.beta_available_2 and not row.beta_available_3 and row.class_available
    assert row.target_status_3 == "outside_target_window" and pd.isna(row.future_beta_3)
    changed = batch.targets.copy()
    changed.loc[
        changed.target_status_3.eq("outside_target_window"), "target_status_3"
    ] = "missing_beta"
    with pytest.raises(ValueError, match="target status"):
        _verify([replace(batch, targets=changed)], plan=plan, windows=(11, 19, 21))
    beyond = y.copy()
    beyond.loc[beyond.session.gt(21), "true_beta"] = np.inf
    assert_frame_equal(
        _sample(x, beyond, clock, plan=plan).targets.set_index(
            ["series_id", "session"]
        ),
        t,
    )

    tail = _sample(
        x[x.series_id.eq("p1")],
        y[y.series_id.eq("p1")],
        clock,
        plan=plan,
        path_ids=["p1"],
        first=21,
        last=30,
        cutoff=30,
    ).targets.iloc[0]
    assert tail.future_beta_2 == 8 and pd.isna(tail.target_session_3)
    assert tail.target_status_3 == "outside_clock" and tail.class_available


def test_all_missing_beta_targets_preserve_numeric_missingness():
    x, truth, clock = _paths()
    targets = _sample(x, truth.assign(true_beta=np.nan), clock).targets
    for horizon in (2, 3):
        assert targets[f"future_beta_{horizon}"].isna().all()
        assert not targets[f"beta_available_{horizon}"].any()
        assert (
            targets.loc[targets.session.eq(11), f"target_status_{horizon}"]
            .eq("missing_beta")
            .all()
        )
    with pytest.raises(ValueError):
        _sample(x, truth.assign(true_beta=pd.NaT), clock)


def test_split_protocol_allocates_each_family_once_independent_of_arrival_order():
    families = [101, 102, 103, 104, 105, 106]
    counts = {
        "training": 2,
        "tuning": 1,
        "probability_calibration": 1,
        "final_evaluation": 2,
    }
    splits = assign_family_splits(families, counts=counts, seed=47)
    assert set(splits) == set(families)
    assert pd.Series(splits).value_counts().to_dict() == counts
    assert assign_family_splits(families[::-1], counts=counts, seed=47) == splits
    with pytest.raises(ValueError, match="once"):
        assign_family_splits([*families, 101], counts=counts, seed=47)
    with pytest.raises(ValueError, match="allocate"):
        assign_family_splits(families[:-1], counts=counts, seed=47)


def test_reject_mixed_families_ambiguous_keys_and_omitted_sessions():
    x, y, clock = _paths()
    bad_family = y.copy()
    bad_family.loc[0, "family_id"] = "G"
    with pytest.raises(ValueError, match="one family"):
        _sample(x, bad_family, clock)
    with pytest.raises(ValueError, match="split assignment"):
        _sample(x, y.replace({"family_id": {"F": "unexpected"}}), clock)
    with pytest.raises(ValueError, match="unique"):
        _sample(x, pd.concat([y, y.iloc[[0]]]), clock)
    with pytest.raises(ValueError, match="truth row"):
        _sample(x, y.loc[y.index != 2], clock)
    with pytest.raises(ValueError, match="feature row"):
        _sample(x.iloc[2:], y, clock)
    with pytest.raises(ValueError, match="same paths"):
        _sample(x, y[y.series_id.ne("p3")], clock)
    with pytest.raises(ValueError, match="common feature columns"):
        _sample(x.assign(true_beta=y.true_beta), y, clock)


def test_dates_shift_by_exchange_sessions_across_a_weekend():
    days = pd.to_datetime(["2014-01-02", "2014-01-03", "2014-01-06", "2014-01-07"])
    x, y, _ = _paths()
    rename = dict(zip([10, 11, 14, 17], days, strict=True))
    x = x[x.session.isin(rename)].assign(session=lambda f: f.session.map(rename))
    y = y[y.session.isin(rename)].assign(session=lambda f: f.session.map(rename))
    row = _sample(
        x, y, TradingCalendar(days), first=days[0], last=days[0], cutoff=days[-1]
    ).targets.iloc[0]
    assert row.target_session_2 == days[2] and row.future_beta_2 == 3.0
    assert row.target_session_3 == days[3] and row.future_beta_3 == 4.0


def test_alternative_observable_schema_does_not_change_alignment_or_admit_truth():
    x, y, clock = _paths()
    x = x[["series_id", "session", "beta_before"]].assign(prior_momentum=0.3)
    args = dict(
        first_signal=11,
        last_signal=14,
        last_target=21,
        plan=_plan(clock, roles={"F": "training", "G": "tuning"}),
    )
    got = build_samples(
        x,
        y,
        clock,
        reference=x,
        feature_columns=("prior_momentum", "beta_before"),
        **args,
    )
    assert list(got.features) == [
        "series_id",
        "session",
        "prior_momentum",
        "beta_before",
    ]
    assert (
        got.targets.query("series_id == 'p1' and session == 11").future_beta_2.item()
        == 4.0
    )
    with pytest.raises(ValueError, match="truth"):
        build_samples(
            x.assign(shock_start=True),
            y.drop(columns="shock_start"),
            clock,
            reference=x.assign(shock_start=True),
            feature_columns=("beta_before", "prior_momentum", "shock_start"),
            **args,
        )
    for key in ("dgp_id", "dgp_version", "innovation_group_id", "signal_session"):
        with pytest.raises(ValueError, match="metadata"):
            build_samples(
                x.assign(**{key: "leak"}),
                y,
                clock,
                reference=x.assign(**{key: "leak"}),
                feature_columns=("beta_before", "prior_momentum", key),
                **args,
            )


@pytest.mark.parametrize("unordered", [set, frozenset])
def test_sample_entry_rejects_unordered_feature_columns(unordered):
    x, y, clock = _paths()
    with pytest.raises(ValueError, match="ordered"):
        build_samples(
            x,
            y,
            clock,
            reference=x,
            feature_columns=unordered(FEATURE_COLUMNS),
            plan=_plan(clock),
            first_signal=11,
            last_signal=14,
            last_target=21,
        )


def _verify(batches, *, plan, windows, path_ids=None):
    verify_sample_delivery(
        batches,
        plan=plan,
        windows=windows,
        path_ids=path_ids,
        feature_spec_id="test-v1",
        feature_columns=FEATURE_COLUMNS,
    )


def test_delivery_keeps_generation_and_lifetime_independent_of_received_rows():
    x, y, clock = _paths()
    wrong = y.copy()
    wrong.attrs["generation_id"] = "other-run"
    with pytest.raises(ValueError, match="generation"):
        _sample(x, wrong, clock)
    missing = x.copy()
    missing.attrs.clear()
    with pytest.raises(ValueError, match="generation"):
        _sample(missing, y, clock)
    with pytest.raises(ValueError, match="truth row"):
        _sample(x, y.drop(y.index[-1]), clock)
    subset = ["p1", "p2"]
    sx, sy = x[x.series_id.isin(subset)], y[y.series_id.isin(subset)]
    with pytest.raises(ValueError, match="planned paths"):
        _sample(sx, sy, clock)
    batch = _sample(sx, sy, clock, path_ids=subset)
    assert not batch.features.attrs
    assert not set(batch.features.columns) & {"family_id", "generation_id", "mechanism"}
    assert not hasattr(batch, "plan")
    _verify([batch], plan=_plan(clock), windows=(11, 19, 21), path_ids=subset)
    with pytest.raises(ValueError, match="Missing"):
        _verify([batch], plan=_plan(clock), windows=(11, 19, 21))


def test_independent_batches_must_agree_with_one_frozen_run():
    x, y, clock = _paths()
    roles = {"F": "training", "G": "final_evaluation"}
    plan = _plan(clock, roles=roles)
    roles["F"] = "final_evaluation"

    def batch(sid, protocol):
        return _sample(
            x[x.series_id.eq(sid)],
            y[y.series_id.eq(sid)],
            clock,
            path_ids=[sid],
            plan=protocol,
        )

    a, b, c = (batch(sid, plan) for sid in ["p1", "p2", "p3"])
    _verify([b, c, a], plan=plan, windows=(11, 19, 21))
    assert a.targets.split.unique().tolist() == ["training"]
    # Published numeric payloads cannot be silently changed before model admission.
    for field, column in (("features", "beta_before"), ("targets", "future_beta_2")):
        revised = replace(a)
        getattr(revised, field).loc[0, column] = 123.0
        with pytest.raises(ValueError, match="changed after"):
            _verify([revised, b, c], plan=plan, windows=(11, 19, 21))

    with pytest.raises(ValueError, match="frozen"):
        _verify(
            [a, batch("p2", _plan(clock, roles=roles)), c],
            plan=plan,
            windows=(11, 19, 21),
        )
    with pytest.raises(ValueError, match="Duplicate"):
        _verify([a, b, c, a], plan=plan, windows=(11, 19, 21))
    with pytest.raises(ValueError, match="window"):
        _verify([a, b, c], plan=plan, windows=(11, 19, 24))
    wrong_features = x[x.series_id.eq("p1")].copy()
    wrong_features.attrs["feature_spec_id"] = "other-spec"
    wrong = _sample(
        wrong_features, y[y.series_id.eq("p1")], clock, path_ids=["p1"], plan=plan
    )
    with pytest.raises(ValueError, match="feature specification"):
        _verify([wrong, b, c], plan=plan, windows=(11, 19, 21))
    alternate = build_samples(
        x[x.series_id.eq("p2")][["series_id", "session", "beta_before"]],
        y[y.series_id.eq("p2")],
        clock,
        reference=x[x.series_id.eq("p2")][["series_id", "session", "beta_before"]],
        plan=plan,
        path_ids=["p2"],
        feature_columns=("beta_before",),
        first_signal=11,
        last_signal=19,
        last_target=21,
    )
    with pytest.raises(ValueError, match="columns"):
        _verify([a, alternate, c], plan=plan, windows=(11, 19, 21))
    a.targets.drop(index=a.targets.index[-1], inplace=True)
    with pytest.raises(ValueError, match="changed after"):
        _verify([a, b, c], plan=plan, windows=(11, 19, 21))


def test_removing_one_session_from_clock_and_both_frames_cannot_shift_supervision():
    x, y, clock = _paths()
    plan = _plan(clock)
    compressed = TradingCalendar(
        clock.sessions[clock.sessions != 14], previous_session=9
    )
    with pytest.raises(ValueError, match="clock"):
        _sample(x[x.session.ne(14)], y[y.session.ne(14)], compressed, plan=plan)
