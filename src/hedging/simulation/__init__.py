"""Shared simulation deliveries; concrete DGPs have their own named modules."""

from importlib import import_module

from .contracts import SimulationOutput

__all__ = ["SimulationOutput"]


def __getattr__(name):
    """Resolve the three public M2 Gaussian names on explicit access."""
    if name in {"SimulatedFamily", "SimulationSettings", "simulate_family"}:
        return getattr(import_module(".gaussian", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
