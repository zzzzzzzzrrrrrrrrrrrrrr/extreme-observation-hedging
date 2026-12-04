"""Align prediction rows and verify the content bound at delivery."""

from dataclasses import fields

from hedging.domain.artifacts import content_digest
from .inputs import Signals, forecast_grid

_KEYS = ["series_id", "signal_session"]
_HKEYS = [*_KEYS, "horizon"]


def _aligned(frame, expected, keys, columns):
    if not frame.columns.is_unique or set(frame) != set(columns):
        raise ValueError("Unexpected prediction columns")
    actual = frame.set_index(keys)
    wanted = expected.set_index(keys).index
    if (
        not actual.index.is_unique
        or len(actual) != len(wanted)
        or not wanted.isin(actual.index).all()
    ):
        raise ValueError("Duplicate, missing or unexpected prediction keys")
    rows = actual.reindex(wanted).reset_index()
    rows.attrs.clear()
    # Preserve the labels and allow downstream methods to publish their own reasons.
    rows["status"] = rows.status.astype(object)
    if not rows.status.map(lambda s: isinstance(s, str) and bool(s.strip())).all():
        raise ValueError("Every prediction requires an availability status")
    return rows


def _horizon_rows(signals, frame, payload):
    grid = forecast_grid(signals)
    rows = _aligned(frame, grid, _HKEYS, [*grid, *payload])
    got, expected = rows.target_session, grid.target_session
    has_target = expected.notna()
    if (
        not got.notna().equals(has_target)
        or not got[has_target].eq(expected[has_target]).all()
    ):
        raise ValueError("Forecast target disagrees with its horizon and trading clock")
    if not rows.status.eq("outside_clock").equals(~has_target):
        raise ValueError("Outside-clock horizons must retain their explicit status")
    return rows


def _prediction_digest(artifact) -> str:
    """Bind a validated delivery, including mutable rows and nested provenance."""
    signals = artifact.signals
    source = (
        signals.identity
        if isinstance(signals, Signals)
        else (
            signals.source_id,
            signals.calendar.clock_id,
            signals.reference_spec_id,
            signals.market_id,
        )
    )
    rows = artifact.rows
    parts = [type(artifact).__name__, source, signals._content_id]
    for item in fields(artifact):
        if item.name not in {"rows", "signals"}:
            parts.extend((item.name, getattr(artifact, item.name)))
    return content_digest(*parts, rows)


def _verify_prediction(artifact) -> None:
    artifact.signals.verify()
    try:
        intact = _prediction_digest(artifact) == artifact.content_id
    except (TypeError, ValueError, AttributeError):
        intact = False
    if not intact:
        raise ValueError("Prediction delivery changed after binding its content")
