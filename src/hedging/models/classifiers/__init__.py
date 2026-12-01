"""Classifier configurations with independent fitted transformations."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .logistic import LogisticClassifier
    from .naive_bayes import GaussianNaiveBayes

__all__ = ["LogisticClassifier", "GaussianNaiveBayes"]


def __getattr__(name):
    if name == "LogisticClassifier":
        from .logistic import LogisticClassifier

        return LogisticClassifier
    if name == "GaussianNaiveBayes":
        from .naive_bayes import GaussianNaiveBayes

        return GaussianNaiveBayes
    raise AttributeError(name)
