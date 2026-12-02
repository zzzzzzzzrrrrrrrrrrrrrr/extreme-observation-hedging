"""Unclipped beta forecasts from fitted and historical-reference sources."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .inputs import (
    Experiment,
    ReferenceInputs,
    Signals,
    _name,
    _numbers,
    check_prediction_spec,
)
from ._validation import _horizon_rows, _prediction_digest, _verify_prediction

__all__ = ["Forecasts"]


@dataclass(frozen=True)
class Forecasts:
    signals: Signals | ReferenceInputs
    experiment: Experiment | None
    method_id: str
    rows: pd.DataFrame
    provenance: Mapping

    def evaluation_rows(self) -> pd.DataFrame:
        """Preserve the observable source stamps when concatenating forecast deliveries."""
        self.verify()
        rows = self.rows.copy()
        if isinstance(self.signals, Signals):
            assert self.experiment is not None  # Enforced by __post_init__.
            rows["plan_id"] = self.experiment.plan_id
            rows["feature_spec_id"] = self.signals.feature_spec_id
            for field in ("dgp_id", "dgp_version"):
                if field in self.signals.rows.attrs:
                    rows[field] = self.signals.rows.attrs[field]
        else:
            rows["reference_spec_id"] = self.signals.reference_spec_id
        return rows

    def __post_init__(self):
        _name(self.method_id)
        if isinstance(self.signals, ReferenceInputs):
            self.signals.verify()
            if (
                self.experiment is not None
                or "training_population_id" in self.provenance
                or self.provenance.get("reference_spec_id")
                != self.signals.reference_spec_id
            ):
                raise ValueError(
                    "A historical reference requires its reference specification and observation source"
                )
            _name(self.provenance.get("forecast_rule"))
        else:
            if not isinstance(self.experiment, Experiment):
                raise ValueError("A fitted forecast requires its training experiment")
            check_prediction_spec(self.experiment, self.signals)
            _name(self.provenance.get("training_population_id"))
        identity = dict(
            source_id=self.signals.source_id,
            clock_id=self.signals.calendar.clock_id,
            method_id=self.method_id,
        )
        supplied = set(identity).intersection(self.rows)
        if supplied and (
            supplied != identity.keys()
            or any(
                not self.rows[key].eq(value).fillna(False).all()
                for key, value in identity.items()
            )
        ):
            raise ValueError(
                "Published forecast identity differs from its supplied source, clock or method"
            )
        rows = _horizon_rows(
            self.signals, self.rows.drop(columns=list(supplied)), ["beta_level"]
        )
        values = _numbers(rows, ["beta_level"])[:, 0]
        if not np.array_equal(np.isfinite(values), rows.status.eq("available")):
            raise ValueError(
                "An available forecast requires a finite, unclipped beta level"
            )
        rows = rows.assign(**identity)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "provenance", deepcopy(dict(self.provenance)))
        self._content_id: str
        object.__setattr__(self, "_content_id", _prediction_digest(self))

    @property
    def content_id(self) -> str:
        return self._content_id

    def verify(self) -> None:
        _verify_prediction(self)
