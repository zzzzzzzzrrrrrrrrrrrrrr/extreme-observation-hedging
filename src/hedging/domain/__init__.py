"""Public market clocks, observable histories and named mechanism identities."""

from typing import TYPE_CHECKING

from .mechanisms import MECHANISMS

if TYPE_CHECKING:
    from .observations import (
        ObservationHistory,
        PairSelection,
        TradingCalendar,
        prepare_observations,
    )

__all__ = [
    "MECHANISMS",
    "ObservationHistory",
    "PairSelection",
    "TradingCalendar",
    "prepare_observations",
]


def __getattr__(name):
    if name in __all__ and name != "MECHANISMS":
        from . import observations

        return getattr(observations, name)
    raise AttributeError(name)
