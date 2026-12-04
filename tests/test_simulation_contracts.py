"""A hand-written path table exercises the shared pipeline without a Gaussian fit."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pandas as pd
import pytest

from hedging.domain import PairSelection, TradingCalendar, prepare_observations
from hedging.features import FEATURE_COLUMNS
from hedging.samples import SamplePlan, build_samples, verify_sample_delivery
from hedging.simulation import FamilyRequest, SimulationOutput, run_monte_carlo
from hedging.simulation.api.contracts import verify_simulation_frame


def schedule():
    return TradingCalendar([10, 13, 15, 20, 21, 28, 34], previous_session=9)


def table_family(family="a", ids=("p7", "p2"), dgp="table", version="v1"):
    clock = schedule()
    market = pd.DataFrame(
        {
            "session": clock.sessions,
            "available_at": clock.sessions,
            "status": "observed",
            "excess_return": [0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.01],
        }
    )
    # The short path ends at close 21; the other path changes beta at 21.
    manifest = pd.DataFrame(
        {
            "series_id": ids,
            "family_id": family,
            "mechanism": ["N", "B"],
            "first_session": 10,
            "first_signal_session": [13, 15],
            "last_session": [21, 34],
            "clock_id": clock.clock_id,
        }
    )
    stocks, labels = [], []
    for sid, mechanism, beta in (
        (ids[0], "N", [0.5] * 5),
        (ids[1], "B", [1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0]),
    ):
        rows = market.iloc[: len(beta)].assign(series_id=sid, is_terminal=False)
        stocks.append(rows.assign(excess_return=rows.excess_return * beta))
        labels.append(
            rows[["series_id", "session"]].assign(
                family_id=family,
                mechanism=mechanism,
                true_beta=beta,
            )
        )
    history = prepare_observations(
        clock, sorted(ids), pd.concat(stocks), market, market_id="m1"
    )
    return SimulationOutput(
        history=history,
        truth=pd.concat(labels, ignore_index=True),
        generation_id="batch-1",
        path_manifest=manifest,
        family_id=family,
        dgp_id=dgp,
        dgp_version=version,
        innovation_group_id="shared-table-7",
    )


def test_common_monte_carlo_caller_accepts_independent_generating_laws():
    from hedging.simulation.methods.gaussian import SimulationSettings, simulate_family

    def table_generator(*, family_id, path_ids, seed):
        # A deterministic table law has no random innovations; its seed is inert.
        ids = tuple(f"{family_id}/{path_ids[state]}" for state in ("N", "B"))
        return table_family(family=family_id, ids=ids)

    calibration = SimpleNamespace(
        source_id="fixture",
        artifact_id="cal-v1",
        market_sd=0.01,
        records=pd.DataFrame(
            {
                "series_id": [17],
                "session": [pd.Timestamp("2010-01-29")],
                "beta_after": [1.0],
                "residual_sd": [0.003],
                "sd_usable": [True],
            }
        ),
    )
    scenario = SimulationSettings(
        warmup_sessions=1,
        sample_sessions=6,
        residual_scale="residual_sd",
        outlier_probability=0,
        outlier_duration=1,
        outlier_scale=1,
        volatility_probability=0,
        volatility_duration=1,
        volatility_multiplier=2,
        beta_jump_probability=0,
        beta_jump_sd=0.2,
        beta_half_life=3,
        risk_free_return=0,
    )
    generators = [partial(simulate_family, calibration, scenario), table_generator]
    requests = [
        FamilyRequest(name, seed, {"N": "p7", "B": "p2"})
        for name, seed in (("a", 19), ("b", 20))
    ]
    for generator in generators:
        outputs = run_monte_carlo(generator, requests)
        assert tuple(output.family_id for output in outputs) == ("a", "b")
        for output in outputs:
            output.verify()
            assert set(output.path_manifest.mechanism) == {"N", "B"}
            assert set(output.path_manifest.series_id) == set(output.history.series_ids)
    assert outputs[0].truth.loc[
        outputs[0].truth.series_id.eq("a/p2"), "true_beta"
    ].tolist() == [1, 1, 1, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="distinct family"):
        run_monte_carlo(table_generator, [requests[0], requests[0]])

    tokens = {"N": 7, "V": "p3", "B": "p2"}
    request = FamilyRequest("independent", 7, tokens)
    tokens.clear()

    def incomplete(*, family_id, path_ids, seed):
        path_ids.pop("V")
        return table_generator(family_id=family_id, path_ids=path_ids, seed=seed)

    with pytest.raises(ValueError, match="requested family/mechanisms"):
        run_monte_carlo(incomplete, [request])
    assert dict(request.path_ids) == {"N": 7, "V": "p3", "B": "p2"}


@pytest.mark.parametrize("token", [[7], True])
def test_family_request_rejects_invalid_private_tokens_at_construction(token):
    with pytest.raises(ValueError):
        FamilyRequest("independent", 7, {"N": token})


@pytest.mark.parametrize("field, value", [("family_id", "other"), ("mechanism", "V")])
def test_truth_ownership_is_checked_at_delivery(field, value):
    output = table_family()
    partial_truth = verify_simulation_frame(output.truth).iloc[[-1, 0]].copy()
    partial_truth["true_beta"] = float("nan")
    replace(output, truth=partial_truth).verify()
    partial_truth.loc[partial_truth.index[0], field] = value
    with pytest.raises(ValueError, match="path manifest"):
        replace(output, truth=partial_truth)


def test_common_caller_rejects_a_manifest_changed_after_generation():
    output = table_family()
    output.path_manifest.loc[0, "first_signal_session"] = 20

    def cached_generator(*, family_id, path_ids, seed):
        return output

    with pytest.raises(ValueError, match="changed after delivery"):
        run_monte_carlo(
            cached_generator, [FamilyRequest("a", 0, {"N": "p7", "B": "p2"})]
        )


@pytest.mark.parametrize("leg", ["stock", "market"])
def test_delivery_identity_includes_facts_released_within_its_clock(leg):
    template = table_family()

    def delivery(value, release):
        market = pd.DataFrame(
            {
                "session": [10],
                "available_at": [10],
                "excess_return": [0.01],
                "status": ["observed"],
            }
        )
        stock = market.assign(series_id="p7", is_terminal=False)
        changed = stock if leg == "stock" else market
        changed.loc[0, ["available_at", "excess_return"]] = [release, value]
        history = prepare_observations(
            template.history.calendar,
            template.history.series_ids,
            stock,
            market,
            market_id=template.history.market_id,
        )
        return replace(template, history=history)

    def value_as_of(output, close):
        rows = output.history.at_close(close).set_index(["series_id", "session"])
        return rows.at[("p7", 10), f"{leg}_excess"]

    original = delivery(0.02, 13)
    revised = delivery(0.80, 13)
    later = delivery(0.02, 15)
    for output in (original, revised, later):
        output.verify()
        assert pd.isna(value_as_of(output, 10))
    assert value_as_of(original, 13) == 0.02
    assert value_as_of(revised, 13) == 0.80
    assert pd.isna(value_as_of(later, 13))
    assert value_as_of(later, 15) == 0.02
    assert len({original.content_id, revised.content_id, later.content_id}) == 3
    # Neither release can be observed by the last permitted close (34).
    assert delivery(0.02, 35).content_id == delivery(0.80, 36).content_id


def observable_features(history):
    from hedging.features.methods.causal import FeatureSettings, build_features
    from hedging.reference.methods.ew import ReferenceSettings, estimate_reference

    pairs = PairSelection(
        stock_terminal=False,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=False,
    )
    ref = estimate_reference(
        history,
        ReferenceSettings(half_life=2, min_observations=2, shrinkage=0),
        start=10,
        end=34,
        residual_selection=pairs,
        update_selection=pairs,
    )
    return build_features(
        ref,
        FeatureSettings(
            lookback_sessions=3,
            min_periods=2,
            fast_half_life=1,
            slow_half_life=3,
            event_threshold=2,
            beta_shrinkage=0,
        ),
    )


def align(output, plan, *, features=None, truth=None):
    if features is None:
        features = output.feature_artifact(
            observable_features, feature_spec_id="causal-v1"
        )
    return build_samples(
        features,
        output.truth if truth is None else truth,
        output.history.calendar,
        reference=features,
        feature_columns=FEATURE_COLUMNS,
        path_ids=output.history.series_ids,
        plan=plan,
        first_signal=15,
        last_signal=20,
        last_target=34,
    )


def verify(batches, plan, ids=None):
    verify_sample_delivery(
        batches,
        plan=plan,
        path_ids=ids,
        windows=(15, 20, 34),
        feature_spec_id="causal-v1",
        feature_columns=FEATURE_COLUMNS,
    )


def test_table_only_delivery_and_independent_expected_grid():
    output = table_family()
    plan = SamplePlan(
        output.path_manifest, family_splits={"a": "training"}, calendars=[schedule()]
    )
    batch = align(output, plan)
    verify([batch], plan)
    target = batch.targets.set_index(["series_id", "session"])
    # Two initial distinct market values identify the slopes .5 and 1 before close 15.
    assert target.loc[("p7", 15), "beta_before"] == pytest.approx(0.5)
    assert target.loc[("p2", 15), "beta_before"] == pytest.approx(1)
    assert target.loc[
        ("p2", 15),
        ["target_session_2", "future_beta_2", "target_session_3", "future_beta_3"],
    ].tolist() == [21, 2.0, 28, 3.0]
    assert target.loc[("p7", 15), "future_beta_2"] == 0.5
    assert target.loc[("p7", 15), "target_status_3"] == "outside_path"
    assert list(batch.features) == ["series_id", "session", *FEATURE_COLUMNS]
    assert not batch.features.attrs
    # Verify published frames before projecting a path/column subset. The
    # reference anchor remains explicit when beta_before is not a predictor.
    published = output.feature_artifact(
        observable_features, feature_spec_id="causal-v1"
    )
    projected = verify_simulation_frame(published).query("series_id == 'p2'")
    names = tuple(name for name in FEATURE_COLUMNS if name != "beta_before")
    single = build_samples(
        projected.drop(columns="beta_before"),
        verify_simulation_frame(output.truth).query("series_id == 'p2'"),
        output.history.calendar,
        reference=projected[["series_id", "session", "beta_before"]],
        feature_columns=names,
        plan=plan,
        path_ids=["p2"],
        first_signal=15,
        last_signal=20,
        last_target=34,
    )
    verify_sample_delivery(
        [single],
        plan=plan,
        path_ids=["p2"],
        windows=(15, 20, 34),
        feature_spec_id="causal-v1",
        feature_columns=names,
    )
    pd.testing.assert_frame_equal(
        single.targets,
        batch.targets.query("series_id == 'p2'").reset_index(drop=True),
    )
    assert "beta_before" not in single.features
    with pytest.raises(ValueError, match="Missing planned paths"):
        verify([], plan)
    # Both tables and their self-reported session list lose the same close.
    cut = replace(
        batch,
        features=batch.features.query("session != 20"),
        targets=batch.targets.query("session != 20"),
        signal_sessions=(15,),
    )
    with pytest.raises(ValueError, match="independent trading calendar"):
        verify([cut], plan)

    # 28 exists on the long path's clock, after the short path has ended.
    late = replace(batch, first_signal=28, last_signal=28, signal_sessions=(28,))
    with pytest.raises(ValueError, match="signal life"):
        verify_sample_delivery(
            [late],
            plan=plan,
            windows=(28, 28, 34),
            feature_spec_id="causal-v1",
            feature_columns=FEATURE_COLUMNS,
        )
    with pytest.raises(ValueError, match="calendar"):
        verify_sample_delivery(
            [replace(batch, last_target=999)],
            plan=plan,
            windows=(15, 20, 999),
            feature_spec_id="causal-v1",
            feature_columns=FEATURE_COLUMNS,
        )


@pytest.mark.parametrize("source", [{"dgp": "other"}, {"version": "v2"}])
def test_same_local_generation_token_cannot_authorize_a_cross_source_join(source):
    a, b = table_family(), table_family(**source)
    plan = SamplePlan(
        a.path_manifest, family_splits={"a": "training"}, calendars=[schedule()]
    )
    cached = a.feature_artifact(observable_features, feature_spec_id="causal-v1")
    # Equal path keys, realized values, calendar and local generation ID.
    with pytest.raises(ValueError, match="different generation"):
        b.feature_artifact(lambda _: cached, feature_spec_id="causal-v1")
    with pytest.raises(ValueError, match="different generation"):
        replace(a, truth=b.truth)
    with pytest.raises(ValueError, match="different generation"):
        replace(a, path_manifest=b.path_manifest)
    with pytest.raises(ValueError, match="planned source"):
        align(a, plan, features=cached, truth=b.truth)
    with pytest.raises(ValueError, match="planned source"):
        align(
            a,
            plan,
            features=b.feature_artifact(
                observable_features, feature_spec_id="causal-v1"
            ),
        )
    without_reference_predictor = verify_simulation_frame(cached).drop(
        columns="beta_before"
    )
    with pytest.raises(ValueError, match="planned source"):
        build_samples(
            without_reference_predictor,
            a.truth,
            a.history.calendar,
            reference=b.feature_artifact(
                observable_features, feature_spec_id="causal-v1"
            ),
            feature_columns=tuple(
                name for name in FEATURE_COLUMNS if name != "beta_before"
            ),
            plan=plan,
            first_signal=15,
            last_signal=20,
            last_target=34,
        )


def test_related_variants_require_a_common_split_and_separate_dgp_deliveries():
    a = table_family()
    b = table_family(family="alias", ids=("q4", "q1"), dgp="alternative")
    manifest = pd.concat([a.path_manifest, b.path_manifest], ignore_index=True)
    with pytest.raises(ValueError, match="innovation groups"):
        SamplePlan(
            manifest,
            family_splits={"a": "training", "alias": "final_evaluation"},
            calendars=[schedule()],
        )
    plan = SamplePlan(
        manifest,
        family_splits={"a": "tuning", "alias": "tuning"},
        calendars=[schedule()],
    )
    first, second = align(a, plan), align(b, plan)
    verify([first], plan, a.history.series_ids)
    verify([second], plan, b.history.series_ids)
    with pytest.raises(ValueError, match="single DGP"):
        verify([first, second], plan)
    with pytest.raises(ValueError, match="provenance"):
        verify([replace(first, dgp_id=second.dgp_id)], plan, a.history.series_ids)
