"""Train state classifiers and select their independently configured algorithms."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .classifier import FittedClassifier, fit_classifier
    from .gradient_boosting import GradientBoostingClassifier
    from .logistic import LogisticClassifier
    from .naive_bayes import GaussianNaiveBayes

__all__ = [
    "fit_classifier",
    "FittedClassifier",
    "LogisticClassifier",
    "GaussianNaiveBayes",
    "GradientBoostingClassifier",
]


def __getattr__(name):
    if name in {"fit_classifier", "FittedClassifier"}:
        from . import classifier

        return getattr(classifier, name)
    if name == "LogisticClassifier":
        from .logistic import LogisticClassifier

        return LogisticClassifier
    if name == "GaussianNaiveBayes":
        from .naive_bayes import GaussianNaiveBayes

        return GaussianNaiveBayes
    if name == "GradientBoostingClassifier":
        from .gradient_boosting import GradientBoostingClassifier

        return GradientBoostingClassifier
    raise AttributeError(name)
