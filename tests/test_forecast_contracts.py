"""Independent component deliveries checked against the shared, hand-computed fixture."""

from dataclasses import replace
from copy import deepcopy
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import pytest

from hedging.models import Experiment, Signals
from hedging.models.combination import combine_forecasts
from hedging.models.api import (
    ExpertLevels,
    Forecasts,
    Probabilities,
    forecast_grid,
)
from hedging.models.prior_adjustment import adjust_prior
from hedging.domain import TradingCalendar
from hedging.strategy import hedge_instructions, revision_targets


def build_handoff():
    fixture = Path(__file__).parent / "fixtures" / "model-handoff.json"
    case = json.loads(fixture.read_text(encoding="utf-8"))
    series = case["series_id"]
    features, scores, levels = [], [], []
    for row in case["signals"]:
        session = row["signal_session"]
        features.append(dict(series_id=series, session=session, **row["features"]))
        key = dict(series_id=series, signal_session=session, status="available")
        horizon = dict(horizon=row["horizon"], target_session=row["target_session"])
        scores.append(key | row["calibrated"])
        levels.append(key | horizon | row["expected"]["expert_levels"])
    # The fixture supplies two of the four expected (signal,horizon) keys. Retain
    # the others as explicitly unavailable, including their known target dates.
    for session, horizon, target in [(100, 2, 104), (101, 3, 112)]:
        levels.append(
            dict(
                series_id=series,
                signal_session=session,
                horizon=horizon,
                target_session=target,
                status="missing_expert",
                **dict.fromkeys("NOVB", np.nan),
            )
        )
    signals = Signals(
        pd.DataFrame(features),
        TradingCalendar(case["sessions"]),
        case["source_id"],
        case["feature_spec_id"],
    )
    experiment = Experiment(
        "hand-fit",
        "hand-plan",
        "hand-dgp",
        "v1",
        case["feature_spec_id"],
        "hand-weights",
    )
    # Different producers publish in different row and mechanism orders.
    signal_fields = ["series_id", "signal_session", "status"]
    timing = ["horizon", "target_session"]
    score_rows = pd.DataFrame(scores[::-1])[[*signal_fields, "V", "O", "N", "B"]]
    level_rows = pd.DataFrame(levels[::-1])[
        [*timing, *signal_fields, "B", "N", "O", "V"]
    ]
    components = case["components"]
    calibrated = Probabilities(
        signals,
        experiment,
        components["classifier"],
        score_rows,
        case["training_prior"],
        training_population_id="same-training-windows",
        stage="calibrated",
        calibrator_id=components["calibrator"],
        calibration_effective_prior=case["calibration_effective_prior"],
        calibration_population_id="separate-calibration-windows",
    )
    experts = ExpertLevels(
        signals,
        experiment,
        components["expert"],
        level_rows,
        training_population_id=calibrated.training_population_id,
    )
    return case, calibrated, experts


@pytest.fixture
def handoff():
    return build_handoff()


def adjusted(case, calibrated):
    return adjust_prior(
        calibrated,
        target_prior=case["target_prior"],
        target_prior_id=case["target_prior_id"],
    )


def check_record(rows, expected):
    actual = rows.loc[
        rows.signal_session.eq(expected["signal_session"])
        & rows.horizon.eq(expected["horizon"])
    ]
    (record,) = actual.to_dict(orient="records")
    level = record.pop("beta_level")
    assert record == {
        key: value for key, value in expected.items() if key != "beta_level"
    }
    if expected["beta_level"] is None:
        assert pd.isna(level)
    else:
        assert level == pytest.approx(expected["beta_level"], abs=1e-12)


def test_hand_oracle_for_both_unclipped_forecast_routes(handoff):
    case, calibrated, experts = handoff
    calibrated = replace(
        calibrated, rows=calibrated.rows.astype({"status": "category"})
    )
    experts = replace(experts, rows=experts.rows.astype({"status": "string"}))
    probabilities = adjusted(case, calibrated)
    for signal in case["signals"]:
        row = probabilities.rows.set_index("signal_session").loc[
            signal["signal_session"]
        ]
        assert row[list("NOVB")].to_dict() == pytest.approx(
            signal["expected"]["adjusted"]
        )

    mixture = combine_forecasts(
        probabilities, experts, method_id=case["method_ids"]["combination"]
    )
    provenance = mixture.provenance
    assert (
        provenance["classifier"],
        provenance["calibrator"],
        provenance["expert"],
    ) == (calibrated.model_id, calibrated.calibrator_id, experts.model_id)
    assert provenance["prior_rule"] == probabilities.prior_rule_id
    assert provenance["target_prior_id"] == case["target_prior_id"]
    assert (
        provenance["calibration_effective_prior"] == case["calibration_effective_prior"]
    )
    assert provenance["training_prior"] == case["training_prior"]
    # Separate direct producer, same exchange-clock protocol.
    direct_rows = forecast_grid(calibrated.signals).assign(
        status="missing_features", beta_level=np.nan
    )
    for signal in case["signals"]:
        use = direct_rows.signal_session.eq(
            signal["signal_session"]
        ) & direct_rows.horizon.eq(signal["horizon"])
        direct_rows.loc[use, "status"] = "available"
        direct_rows.loc[use, "beta_level"] = signal["direct_beta_level"]
    direct = Forecasts(
        calibrated.signals,
        calibrated.experiment,
        case["method_ids"]["direct"],
        direct_rows.astype({"status": "string"}),
        {"training_population_id": calibrated.training_population_id},
    )
    with pytest.raises(ValueError, match="must be numeric"):
        replace(direct, rows=direct.rows.assign(beta_level=pd.Timestamp("2020-01-01")))
    for wrong_status in (None, "  ", "outside_clock"):
        wrong = direct_rows.astype({"status": "string"})
        wrong.loc[0, "status"] = wrong_status
        with pytest.raises(ValueError, match="availability status|Outside-clock"):
            replace(direct, rows=wrong)
    for result in (direct, mixture):
        expected = [
            r for r in case["expected_forecasts"] if r["method_id"] == result.method_id
        ]
        assert len(result.rows) == 4 and len(expected) == 2
        for record in expected:
            check_record(result.rows, record)
    # A trusted local delivery can be saved and reloaded without rebinding it.
    for result in (calibrated, probabilities, experts, direct, mixture):
        restored = pickle.loads(pickle.dumps(result))
        restored.verify()
        assert restored.content_id == result.content_id

    # A new delivery can share a fitted method without sharing its bound content.
    rows = mixture.rows.copy()
    rows.loc[rows.status.eq("available"), "beta_level"] = -1.0
    provenance = deepcopy(mixture.provenance)
    alternative = Forecasts(
        mixture.signals, mixture.experiment, mixture.method_id, rows, provenance
    )
    assert alternative.method_id == mixture.method_id
    assert alternative.content_id != mixture.content_id
    assert replace(mixture).content_id == mixture.content_id
    rows.loc[:, "beta_level"] = 99.0
    provenance["target_prior"]["N"] = 0.99
    alternative.verify()
    assert alternative.provenance["target_prior"] == case["target_prior"]
    assert (
        alternative.rows.loc[alternative.rows.status.eq("available"), "beta_level"]
        .eq(-1.0)
        .all()
    )


def test_missing_expert_depends_on_its_named_adjusted_mass(handoff):
    case, calibrated, experts = handoff
    levels = experts.rows.copy()
    levels["O"] = np.nan
    result = combine_forecasts(
        adjusted(case, calibrated),
        replace(experts, rows=levels),
        method_id=case["method_ids"]["combination"],
    )
    check_record(result.rows, case["missing_expert_case"]["expected_forecast"])
    # Signal 100 places zero mass on O. Its level of 2.0 remains identified.
    check_record(result.rows, case["expected_forecasts"][0])


def test_unsupported_prior_and_zero_normalizer_have_distinct_outcomes(handoff):
    case, calibrated, _ = handoff
    source = {"N": 0.5, "O": 0.5, "V": 0.0, "B": 0.0}
    scores = calibrated.rows.copy()
    scores.loc[:, list("NOVB")] = [
        [1, 0, 0, 0] if s == 100 else [0, 1, 0, 0] for s in scores.signal_session
    ]
    delivered = replace(calibrated, rows=scores, calibration_effective_prior=source)
    with pytest.raises(ValueError, match="support"):
        adjusted(case, delivered)
    result = adjust_prior(
        delivered,
        target_prior={"N": 0, "O": 1, "V": 0, "B": 0},
        target_prior_id="only-O",
    ).rows.set_index("signal_session")
    assert (
        result.loc[100, "status"] == "zero_adjusted_mass"
        and result.loc[100, list("NOVB")].isna().all()
    )
    assert result.loc[101, "status"] == "available" and result.loc[
        101, list("NOVB")
    ].tolist() == [0, 1, 0, 0]


def test_combination_rejects_unadjusted_or_misattributed_components(handoff):
    case, calibrated, experts = handoff
    method = case["method_ids"]["combination"]
    with pytest.raises(ValueError):
        combine_forecasts(calibrated, experts, method_id=method)
    probs = adjusted(case, calibrated)
    signals = experts.signals
    spec = "another-feature-version"
    incompatible = [
        replace(experts, signals=replace(signals, source_id="another-release")),
        replace(
            experts,
            signals=replace(
                signals, calendar=TradingCalendar([*case["sessions"], 115])
            ),
        ),
        replace(
            experts,
            experiment=replace(experts.experiment, dgp_version="another-version"),
        ),
        replace(
            experts,
            signals=replace(signals, feature_spec_id=spec),
            experiment=replace(experts.experiment, feature_spec_id=spec),
        ),
        replace(experts, training_population_id="another-window-set"),
    ]
    for other in incompatible:
        with pytest.raises(ValueError):
            combine_forecasts(probs, other, method_id=method)

    wrong_date = experts.rows.copy()
    wrong_date.loc[
        wrong_date.signal_session.eq(100) & wrong_date.horizon.eq(3), "target_session"
    ] = 112
    with pytest.raises(ValueError):
        replace(experts, rows=wrong_date)
    with pytest.raises(ValueError):
        replace(signals, rows=signals.rows.assign(future_beta_2=1.0))

    signals.rows.loc[0, "session"] = 999
    with pytest.raises(ValueError, match="changed after binding"):
        forecast_grid(signals)


@pytest.mark.parametrize(
    "edited",
    [
        "calibrated",
        "adjusted",
        "experts",
        "forecast",
        "provenance",
        "nested_provenance",
    ],
)
def test_published_prediction_edits_are_rejected_at_handoff(handoff, edited):
    # These changes remain numerically/schema-valid: constructor revalidation
    # alone cannot protect the already published model/calibration identity.
    case, calibrated, experts = handoff
    probabilities = adjusted(case, calibrated)
    method = case["method_ids"]["combination"]
    forecast = combine_forecasts(probabilities, experts, method_id=method)
    consumers = []
    if edited in {"calibrated", "adjusted"}:
        record = calibrated if edited == "calibrated" else probabilities
        record.rows.loc[record.rows.signal_session.eq(101), list("NOVB")] = [1, 0, 0, 0]
        consumers.append(
            (lambda: adjusted(case, calibrated))
            if edited == "calibrated"
            else (lambda: combine_forecasts(probabilities, experts, method_id=method))
        )
    elif edited == "experts":
        experts.rows.loc[
            experts.rows.signal_session.eq(101) & experts.rows.horizon.eq(2), "N"
        ] = -1.0
        consumers.append(
            lambda: combine_forecasts(probabilities, experts, method_id=method)
        )
    else:
        if edited == "forecast":
            forecast.rows.loc[
                forecast.rows.signal_session.eq(101) & forecast.rows.horizon.eq(2),
                "beta_level",
            ] = -1.0
        elif edited == "provenance":
            forecast.provenance["training_population_id"] = "other-training-windows"
        else:
            forecast.provenance["target_prior"]["N"] = 0.99
        consumers.extend(
            [
                lambda: hedge_instructions(
                    forecast,
                    strategy_id="test",
                    hedge_id="SPY",
                    band=0.01,
                    limits=(-2, 2),
                ),
                lambda: revision_targets(forecast, limits=(-2, 2)),
                forecast.evaluation_rows,
            ]
        )
    for consume in consumers:
        with pytest.raises(ValueError, match="changed after"):
            consume()


def test_declared_feature_extensions_cannot_admit_truth_or_identity_metadata(handoff):
    _, calibrated, _ = handoff
    signals = calibrated.signals
    for forbidden in (
        "true_beta",
        "future_beta_2",
        "mechanism",
        "family_id",
        "seed",
        "source_id",
    ):
        rows = signals.rows.assign(**{forbidden: 1.0})
        with pytest.raises(ValueError, match="observable feature"):
            replace(
                signals,
                rows=rows,
                feature_columns=(*signals.feature_columns, forbidden),
            )
    extra = signals.rows.assign(causal_observable=0.5)
    with pytest.raises(ValueError, match="schema"):
        replace(signals, rows=extra)
