"""Registry of the three lecture classifiers.

Importing the package gives you:
    MODEL_REGISTRY["naive_bayes"]
    MODEL_REGISTRY["logistic_regression"]
    MODEL_REGISTRY["linear_svm"]
"""

from __future__ import annotations

from classifiers.linear_svm_classifier import LinearSVMClassifier
from classifiers.logistic_regression_classifier import LogisticRegressionClassifier
from classifiers.naive_bayes_classifier import NaiveBayesClassifier

MODEL_REGISTRY = {
    NaiveBayesClassifier.kind: NaiveBayesClassifier,
    LogisticRegressionClassifier.kind: LogisticRegressionClassifier,
    LinearSVMClassifier.kind: LinearSVMClassifier,
}

MODEL_DISPLAY_NAMES = {
    key: cls.display_name for key, cls in MODEL_REGISTRY.items()
}

__all__ = [
    "LinearSVMClassifier",
    "LogisticRegressionClassifier",
    "MODEL_DISPLAY_NAMES",
    "MODEL_REGISTRY",
    "NaiveBayesClassifier",
]
