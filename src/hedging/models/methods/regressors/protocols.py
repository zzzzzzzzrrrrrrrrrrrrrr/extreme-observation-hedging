"""Numeric regressors accepted by the correction-head and direct candidates."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

__all__ = ["RegressorAlgorithm", "RegressorPredictor"]


class RegressorPredictor(Protocol):
    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]: ...


class RegressorAlgorithm(Protocol):
    def fit(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        *,
        sample_weight: NDArray[np.float64],
    ) -> RegressorPredictor: ...
