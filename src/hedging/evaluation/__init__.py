"""Public research evaluation functions. Call with a prespecified observation grid."""

from .alarms import alarm_summary, calibrate_alarm, paired_alarm_summary
from .background import diagnose_group, summarize_background
from .coverage import expected_sessions, reconcile
from .forecasts import evaluate_beta_forecasts
from .inference import calendar_block_interval, family_interval
from .probabilities import probability_diagnostics
from .replays import aggregate_account_risk, evaluate_replays, hedge_effectiveness
from .revisions import (
    expected_event_keys,
    paired_event_losses,
    revision_loss_units,
    score_revisions,
    select_events,
)

__all__ = [
    "aggregate_account_risk",
    "alarm_summary",
    "calibrate_alarm",
    "calendar_block_interval",
    "diagnose_group",
    "evaluate_beta_forecasts",
    "evaluate_replays",
    "expected_event_keys",
    "expected_sessions",
    "family_interval",
    "hedge_effectiveness",
    "paired_alarm_summary",
    "paired_event_losses",
    "probability_diagnostics",
    "reconcile",
    "revision_loss_units",
    "score_revisions",
    "select_events",
    "summarize_background",
]
