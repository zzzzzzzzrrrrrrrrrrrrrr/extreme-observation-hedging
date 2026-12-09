"""Bounded real-development calls for the current full-stack experiment.

Importing this module does not access data. The caller supplies the permitted
2006--2011 market calendar and frozen simulation fits. Licensed row outputs
belong in the caller's ignored report directory, never in notebook outputs.
"""

from dataclasses import asdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hedging.domain import PairSelection, TradingCalendar
from hedging.models import Signals
from hedging.real_data import load_study_observations
from hedging.reference.methods.ew import estimate_reference

from fullstack_evaluation import replay_and_revisions
from fullstack_experiment import (
    FEATURE_COLUMNS,
    FEATURE_SPEC_ID,
    REFERENCE,
    observable_features,
    write_json,
)
from fullstack_models import predict_models


SPY_PERMNO = 84398
REFERENCE_SPEC_ID = "ew63-cumulative60/v1"


def _calendar(study_directory, market):
    if not isinstance(market, pd.Series) or not isinstance(
        market.index, pd.DatetimeIndex
    ):
        raise TypeError("Supply the permitted market Series with a dated index")
    sessions = market.index
    if (
        sessions.empty
        or sessions[0].year != 2006
        or sessions[-1].year != 2011
        or not sessions.is_unique
        or not sessions.is_monotonic_increasing
    ):
        raise ValueError("The supplied calendar must be ordered within 2006--2011")
    # Predicate pushdown is essential: the original extract includes sealed years.
    prior = pd.read_parquet(
        study_directory / "daily",
        columns=["permno", "dlycaldt"],
        filters=[
            ("dlycaldt", ">=", date(2005, 12, 1)),
            ("dlycaldt", "<", date(2006, 1, 1)),
            ("permno", "=", SPY_PERMNO),
        ],
    )
    dates = pd.DatetimeIndex(pd.to_datetime(prior.dlycaldt))
    if (
        dates.empty
        or dates.hasnans
        or not dates.is_unique
        or not prior.permno.eq(SPY_PERMNO).all()
        or not ((dates >= "2005-12-01") & (dates < "2006-01-01")).all()
    ):
        raise ValueError("The bounded SPY predecessor query returned invalid dates")
    return TradingCalendar(sessions, previous_session=dates.max())


def _source_id(history, market_facts):
    """Hash only already permitted observable frames, not the original files."""
    digest = sha256(b"fullstack-real-development-observations/v1")
    digest.update(history.calendar.clock_id.encode())
    facts = history.at_session_closes()
    for frame in (facts, market_facts):
        digest.update(repr(tuple(frame.columns)).encode())
        digest.update(
            pd.util.hash_pandas_object(frame, index=False)
            .to_numpy(dtype="<u8")
            .tobytes()
        )
    return "real-development/" + digest.hexdigest()


def _forecast_coverage(predictions):
    frames = []
    for method, delivery in predictions.forecasts.items():
        frame = delivery.rows
        counts = (
            frame.groupby(["horizon", "status"], dropna=False)
            .size()
            .rename("rows")
            .reset_index()
        )
        totals = frame.groupby("horizon").size()
        counts["expected_rows"] = counts.horizon.map(totals)
        counts["fraction"] = counts.rows / counts.expected_rows
        frames.append(counts.assign(method_id=method))
    return pd.concat(frames, ignore_index=True)


def run_real_development(fits, *, study_directory, market, output: Path, policy):
    """Run fixed-cohort 2011 replay/events using frozen simulation-trained fits.

    References initialize in 2006. Model signals start at the final 2010 close
    and end two sessions before the final 2011 close. Their first scheduled
    execution is the first 2011 close, affecting the second 2011 return interval.
    The preceding close initializes all accounts with the common policy ratio.
    Actual missed/deferred execution remains explicit in the replay records.
    """
    study_directory, output = Path(study_directory), Path(output)
    if (
        tuple(policy.limits) != (-1.0, 3.0)
        or policy.initial_ratio != 1.0
        or policy.stock_cost_bps != 0
        or policy.hedge_cost_bps != 0
        or policy.exit_hedge != "first_tradable_close"
    ):
        raise ValueError("Supply the approved idealized full-stack replay policy")
    calendar = _calendar(study_directory, market)
    sessions = calendar.sessions
    before = sessions[sessions.year == 2010]
    scored = sessions[sessions.year == 2011]
    if len(before) < 2 or len(scored) < 4:
        raise ValueError("Initialization and h2/h3 scoring need complete date tails")
    first, first_signal = before[-2], before[-1]
    last_signal = calendar.shift(scored[-1], -2)
    expected_signals = sessions[(sessions >= first_signal) & (sessions <= last_signal)]
    prepared = load_study_observations(
        study_directory, calendar=calendar, rf_unit="decimal"
    )
    history = prepared.history
    if len(history.series_ids) != 500 or history.market_id != SPY_PERMNO:
        raise ValueError("Retain the complete original fixed 500-stock SPY cohort")
    if history.calendar.clock_id != calendar.clock_id:
        raise ValueError("Loaded observations changed the supplied market calendar")
    source_id = _source_id(history, prepared.market_facts)
    keys = ["series_id", "session"]
    execution = prepared.market_facts.loc[
        prepared.market_facts.session.between(first, scored[-1]),
        [*keys, "stock_can_trade", "market_can_trade"],
    ].copy()
    flags = ["stock_can_trade", "market_can_trade"]
    unknown = execution[keys].copy()
    for column in flags:
        unknown[f"{column}_unknown"] = execution[column].isna()
        execution[column] = execution[column].fillna(False).astype(bool)
    unknown_flags = [f"{column}_unknown" for column in flags]
    unknown = unknown.loc[unknown[unknown_flags].any(axis=1)].copy()
    del prepared

    selection = PairSelection(
        stock_terminal=False,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=False,
    )
    reference = estimate_reference(
        history,
        REFERENCE,
        residual_selection=selection,
        update_selection=selection,
        start=sessions[0],
        end=sessions[-1],
    )
    features = observable_features(reference)
    features = features.loc[features.session.isin(expected_signals)].copy()
    signal_rows = features[[*keys, *FEATURE_COLUMNS]].copy()
    signals = Signals(
        signal_rows,
        calendar,
        source_id,
        FEATURE_SPEC_ID,
        feature_columns=FEATURE_COLUMNS,
    )
    if len(signals.rows) != 500 * len(expected_signals):
        raise ValueError("Inference must retain every fixed-cohort stock/session")
    del signal_rows
    predictions = predict_models(
        fits, signals, reference, reference_spec_id=REFERENCE_SPEC_ID
    )
    results = replay_and_revisions(
        history,
        reference,
        features,
        predictions,
        policy=policy,
        first=first,
        last=scored[-1],
        score_first=scored[0],
        score_last=scored[-1],
        events_first=scored[0],
        events_last=last_signal,
        selection=selection,
        source_id=source_id,
        execution_facts=execution,
        expected_signals=expected_signals,
    )
    del features, reference, history, execution
    output.mkdir(parents=True, exist_ok=True)
    files = {}

    def save(name, frame):
        path = output / f"{name}.parquet"
        if any(name is not None for name in frame.index.names):
            frame = frame.reset_index()
        frame.to_parquet(path, index=False)
        files[name] = path.name

    for name, value in results.items():
        if isinstance(value, dict):
            value = pd.concat(
                [frame.assign(method_id=method) for method, frame in value.items()],
                ignore_index=True,
            )
        save(name.replace("_", "-"), value)
    save("unknown-tradability", unknown)
    save("forecast-coverage", _forecast_coverage(predictions))
    save(
        "forecasts",
        pd.concat(
            [forecast.evaluation_rows() for forecast in predictions.forecasts.values()],
            ignore_index=True,
        ),
    )
    for stage, probabilities in (
        ("raw", predictions.raw_probabilities),
        ("calibrated", predictions.calibrated_probabilities),
        ("adjusted", predictions.adjusted_probabilities),
    ):
        save(
            f"probability-{stage}",
            probabilities.rows.assign(source_id=source_id, stage=probabilities.stage),
        )
    save("expert-levels", predictions.expert_levels.rows)
    expected_features = signals.rows.loc[:, FEATURE_COLUMNS]
    finite_features = np.isfinite(
        expected_features.to_numpy(dtype=float, na_value=np.nan)
    ).all(axis=1)
    audit = {
        "source_id": source_id,
        "source_identity": "Hash of permitted observable frames and calendar only",
        "clock_id": calendar.clock_id,
        "fixed_cohort_stocks": 500,
        "cohort_rule": "Original fixed cohort; no training-anchor subset selection",
        "access": {
            "isolation": "Protocol-limited access; no account-level physical isolation",
            "return_data_first": str(sessions[0].date()),
            "return_data_last": str(sessions[-1].date()),
            "previous_session": str(calendar.previous_session.date()),
            "predecessor_query": "December 2005 SPY identity/date columns only",
            "earlier_exit_metadata": "Existing loader reads earlier terminal PERMNOs",
            "sealed_period": "2015--2025 not read",
            "mixed_period_files": "Date filters at read; never fully loaded or hashed",
        },
        "rf_unit": "decimal; existing study assumption retained",
        "market_argument": "Supplied dates define the calendar; returns come from study",
        "reference": asdict(REFERENCE),
        "selection": asdict(selection),
        "feature_spec_id": FEATURE_SPEC_ID,
        "feature_columns": list(FEATURE_COLUMNS),
        "model_fit_audit": fits.audit,
        "policy": asdict(policy),
        "timing": {
            "initialization_close": str(first.date()),
            "first_signal_close": str(first_signal.date()),
            "first_scheduled_execution": str(scored[0].date()),
            "first_new_instruction_return": str(scored[1].date()),
            "first_scored_return": str(scored[0].date()),
            "last_scored_return": str(scored[-1].date()),
            "first_event": str(scored[0].date()),
            "last_event_and_signal": str(last_signal.date()),
            "model_horizons": [2, 3],
            "event_scoring_horizons": [1],
            "event_cooldown_sessions": 0,
            "first_year_return": "Common initial exposure; no new instruction yet",
        },
        "coverage": {
            "score_sessions": len(scored),
            "expected_score_stock_sessions": 500 * len(scored),
            "expected_inference_stock_sessions": len(signals.rows),
            "complete_feature_stock_sessions": int(finite_features.sum()),
            "unknown_tradability_stock_sessions": len(unknown),
            "unknown_tradability_stocks": int(unknown.series_id.nunique()),
            "unknown_tradability_dates": int(unknown.session.nunique()),
            **{column: int(unknown[column].sum()) for column in unknown_flags},
        },
        "unknown_tradability_rule": (
            "Unknown means no explicit trading permission: use False for execution; "
            "retain unknown records, not known suspensions; return facts unchanged"
        ),
        "prediction_fallback": (
            "Raw beta forecasts retained; EW fallback only in instructions, "
            "recorded in instruction-audit"
        ),
        "interpretation": (
            "Adaptive 2011 development evidence; idealized return replay; "
            "no known real-data mechanism labels or true-beta targets"
        ),
        "uncertainty": "Not computed here; caller uses synchronized calendar blocks",
        "files": files,
    }
    write_json(output / "real-summary.json", audit)
    # Paths and aggregate counts only: no licensed per-stock rows escape to a cell.
    return json.loads(
        json.dumps(
            {
                "source_id": source_id,
                "previous_session": audit["access"]["previous_session"],
                "fixed_cohort_stocks": 500,
                "coverage": audit["coverage"],
                "summary": "real-summary.json",
                "files": files,
            },
            default=str,
        )
    )
