"""Public market clocks, observable histories and named mechanism identities."""

from .mechanisms import MECHANISMS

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
