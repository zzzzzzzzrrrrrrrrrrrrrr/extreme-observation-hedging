"""Estimator calls used by the candidate state-classification fitter."""

from collections.abc import Mapping
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

__all__ = ["ClassifierAlgorithm", "ClassifierPredictor"]


class ClassifierPredictor(Protocol):
    def predict(self, x: NDArray[np.float64]) -> Mapping[str, NDArray[np.float64]]: ...


class ClassifierAlgorithm(Protocol):
    def fit(
        self,
        x: NDArray[np.float64],
        y: NDArray,
        *,
        sample_weight: NDArray[np.float64],
    ) -> ClassifierPredictor: ...
