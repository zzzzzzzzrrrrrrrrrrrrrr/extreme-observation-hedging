"""Gaussian family generator with explicitly selected innovations and mechanisms."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .calibration import calibrate_simulator
    from .generator import SimulatedFamily, SimulationSettings, simulate_family

__all__ = [
    "SimulatedFamily",
    "SimulationSettings",
    "calibrate_simulator",
    "simulate_family",
]


def __getattr__(name):
    if name == "calibrate_simulator":
        from .calibration import calibrate_simulator

        return calibrate_simulator
    if name in __all__:
        from . import generator

        return getattr(generator, name)
    raise AttributeError(name)
