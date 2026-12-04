"""Read trusted research inputs produced before the method packages were separated."""

import pickle
from typing import BinaryIO

__all__ = ["load_research_pickle"]

_MOVED_MODULES = {
    "hedging.simulation.calibration": "hedging.simulation.methods.gaussian.calibration",
    "hedging.models.classifier": "hedging.models.methods.state.classifier",
    "hedging.models.classifiers.logistic": "hedging.models.methods.state.logistic",
    "hedging.models.probabilities": "hedging.models.methods.calibration.temperature",
    "hedging.models.experts": "hedging.models.methods.conditional_beta.correction",
    "hedging.models.direct": "hedging.models.methods.direct_beta.direct",
    "hedging.models.regressors.ridge": "hedging.models.methods.regressors.ridge",
}

# These source modules were split across multiple owners.
_MOVED_NAMES = {
    ("hedging.models.contracts", "Experiment"): ("hedging.models.api", "Experiment"),
    ("hedging.models.contracts", "_NamedPrior"): (
        "hedging.models.api.probabilities",
        "NamedPrior",
    ),
    ("hedging.reference", "ReferenceSettings"): (
        "hedging.reference.methods.ew",
        "ReferenceSettings",
    ),
    ("hedging.reference", "FeatureSettings"): (
        "hedging.features.methods.causal",
        "FeatureSettings",
    ),
}


class _ResearchUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        module, name = _MOVED_NAMES.get(
            (module, name), (_MOVED_MODULES.get(module, module), name)
        )
        return super().find_class(module, name)


def load_research_pickle(stream: BinaryIO):
    """Load a trusted calibration, development bundle or fitted estimator archive."""
    return _ResearchUnpickler(stream).load()
