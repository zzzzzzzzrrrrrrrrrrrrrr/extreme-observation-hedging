"""Independent raw-shrinkage counterexamples and alignment checks."""

import numpy as np
import pandas as pd
import pytest
from hedging.models.methods.forecast_blend import blend_forecast_rows


def _rows(values, method):
    values = np.asarray(values, dtype=float)
    return pd.DataFrame(
        dict(
            source_id="source",
            clock_id="clock",
            series_id=range(len(values)),
            signal_session=1,
            horizon=2,
            target_session=3,
            status=np.where(np.isfinite(values), "available", "missing_features"),
            beta_level=values,
            method_id=method,
        )
    )


def test_raw_blend_before_clip_and_keyed_alignment():
    result = blend_forecast_rows(
        _rows([5, -5], "model"), _rows([1, 1], "EW").iloc[::-1], method_id="half"
    ).set_index("series_id")
    assert result.loc[0, "beta_level"] == 3
    assert result.loc[1, "beta_level"] == -2


def test_missing_primary_defers_to_fallback_and_missing_reference_blocks():
    result = blend_forecast_rows(
        _rows([np.nan, 2, np.nan], "model"),
        _rows([1, np.nan, np.nan], "EW"),
        method_id="half",
    )
    assert result.status.tolist() == [
        "missing_features",
        "missing_reference",
        "missing_reference",
    ]
    assert result.beta_level.isna().all()
    assert len(result) == 3


def test_missing_reference_rows_or_source_mismatch_are_not_dropped():
    for reference in (_rows([1], "EW"), _rows([1, 2], "EW").assign(source_id="other")):
        with pytest.raises(ValueError, match="identical scheduled keys"):
            blend_forecast_rows(_rows([1, 2], "model"), reference, method_id="half")


def test_outside_clock_targets_remain_explicit_unavailable_rows():
    model = _rows([1, np.nan], "model")
    reference = _rows([2, np.nan], "EW")
    for frame in (model, reference):
        frame.loc[1, "target_session"] = np.nan
        frame.loc[1, "status"] = "outside_clock"
    result = blend_forecast_rows(model, reference, method_id="half")
    assert len(result) == 2
    assert result.loc[0, "beta_level"] == 1.5
    assert result.loc[1, "status"] == "outside_clock"
    assert pd.isna(result.loc[1, "target_session"])


def test_real_summary_accepts_public_method_column():
    from types import SimpleNamespace
    from hedging.domain import TradingCalendar
    from hedging.evaluation.forecast_revision import summarize_real_revisions

    methods = ["EW", "mixture", "direct", "mixture_half", "direct_half"]
    dates = pd.date_range("2011-01-03", periods=3, freq="B")
    clock = TradingCalendar(dates, previous_session="2010-12-31")
    daily = pd.DataFrame(
        [
            dict(method=m, session=date, gross_mse=loss, paired_stocks=count)
            for m in methods
            for date, loss, count in zip(dates, [1.0, 4.0, 7.0], [2, 1, 1], strict=True)
        ]
    )
    summary = pd.DataFrame(
        dict(method=methods, gross_mse=4.0, unhedged_mse=8.0, hedge_effectiveness=0.5)
    )
    paired = pd.DataFrame(
        [dict(method=m, series_id=sid) for m in methods for sid in (1, 2, 1, 1)]
    )
    replays = {
        m: pd.DataFrame(
            dict(
                session=dates,
                series_id=1,
                status="available",
                hedge_turnover_proxy=[1.0, 2.0, 3.0],
            )
        )
        for m in methods
    }
    result, intervals = summarize_real_revisions(
        SimpleNamespace(daily=daily, summary=summary, paired=paired),
        replays,
        calendar=clock,
        first=dates[0],
        last=dates[-1],
        uncertainty=dict(
            draws=9, confidence=0.95, seed=7, real_calendar_block_length=1
        ),
    )
    assert result["mse"] == dict.fromkeys(methods, 4.0)
    assert result["turnover_proxy_2011"] == dict.fromkeys(methods, 6.0)
    assert intervals.estimate.eq(0).all()
    assert intervals.finite_draws.eq(9).all()
