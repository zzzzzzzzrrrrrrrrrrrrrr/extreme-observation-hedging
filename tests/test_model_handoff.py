"""Check the shared hand oracle against the M2 clock, features and exact arithmetic."""

from decimal import Decimal
import json
from pathlib import Path

from hedging.observations import TradingCalendar
from hedging.reference import FEATURE_COLUMNS


FIXTURE = Path(__file__).parent / "fixtures" / "model-handoff.json"


def _forecast(case, row, route, beta_level, status):
    return {
        "source_id": case["source_id"],
        "clock_id": case["clock_id"],
        "series_id": case["series_id"],
        "method_id": case["method_ids"][route],
        "signal_session": row["signal_session"],
        "horizon": row["horizon"],
        "target_session": row["target_session"],
        "status": status,
        "beta_level": beta_level,
    }


def test_two_signal_closes_share_a_target_and_expose_only_operational_features():
    case = json.loads(FIXTURE.read_text(encoding="utf-8"))
    clock = TradingCalendar(case["sessions"])
    assert clock.clock_id == case["clock_id"]
    previous, current = case["signals"]
    assert clock.shift(previous["signal_session"], 1) == current["signal_session"]
    for row in case["signals"]:
        assert set(row["features"]) == set(FEATURE_COLUMNS)
        assert clock.shift(row["signal_session"], row["horizon"]) == 107
        assert row["target_session"] == 107


def test_named_probability_and_beta_level_oracles_for_both_forecast_routes():
    case = json.loads(FIXTURE.read_text(encoding="utf-8"), parse_float=Decimal)
    states = ("N", "O", "V", "B")
    source = case["calibration_effective_prior"]
    target = case["target_prior"]
    forecasts = []
    for row in case["signals"]:
        expected = row["expected"]
        mass = {s: row["calibrated"][s] * target[s] / source[s] for s in states}
        total = sum(mass.values())
        levels = {
            s: row["features"]["beta_before"] + row["expert_corrections"][s]
            for s in states
        }
        assert levels == expected["expert_levels"]
        assert {s: mass[s] / total for s in states} == expected["adjusted"]
        mixture = sum(mass[s] * levels[s] for s in states) / total
        forecasts.append(_forecast(case, row, "combination", mixture, "available"))
        forecasts.append(
            _forecast(case, row, "direct", row["direct_beta_level"], "available")
        )

    def key(result):
        return result["signal_session"], result["method_id"]

    assert sorted(forecasts, key=key) == sorted(case["expected_forecasts"], key=key)


def test_missing_positive_mass_expert_has_no_unique_combination():
    case = json.loads(FIXTURE.read_text(encoding="utf-8"), parse_float=Decimal)
    missing = case["missing_expert_case"]
    row = next(
        signal
        for signal in case["signals"]
        if signal["signal_session"] == missing["signal_session"]
    )
    weights = row["expected"]["adjusted"]
    unknown = missing["missing_mechanism"]
    # Two possible completions for the missing level, +1 and -1, give
    # different mixture forecasts even though every supplied input agrees.
    assert 2 * weights[unknown] == Decimal("0.48")
    assert (
        _forecast(case, row, "combination", None, "missing_expert")
        == missing["expected_forecast"]
    )
