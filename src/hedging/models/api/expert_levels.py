"""Conditional beta levels on the declared signal, horizon and state grid."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from .inputs import Experiment, Signals, _name, _numbers, check_prediction_spec
from ._validation import _horizon_rows, _prediction_digest, _verify_prediction

__all__ = ["ExpertLevels"]


@dataclass(frozen=True)
class ExpertLevels:
    signals: Signals
    experiment: Experiment
    model_id: str
    rows: pd.DataFrame
    training_population_id: str = field(kw_only=True)

    def __post_init__(self):
        check_prediction_spec(self.experiment, self.signals)
        _name(self.model_id)
        _name(self.training_population_id)
        rows = _horizon_rows(self.signals, self.rows, MECHANISMS)
        levels = _numbers(rows, MECHANISMS)
        if not np.isnan(levels[~rows.status.eq("available")]).all():
            raise ValueError("An unavailable expert record must have missing levels")
        object.__setattr__(self, "rows", rows)
        self._content_id: str
        object.__setattr__(self, "_content_id", _prediction_digest(self))

    @property
    def content_id(self) -> str:
        return self._content_id

    def verify(self) -> None:
        _verify_prediction(self)
