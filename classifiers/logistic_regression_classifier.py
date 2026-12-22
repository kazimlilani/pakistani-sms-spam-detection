"""Logistic Regression — a linear probability model on TF-IDF features.

Lecture explanation
-------------------
TF-IDF turns each message into a sparse numeric vector x.  The model learns
one weight w_i per feature and one bias b:

       z = w . x + b
       p(spam | x) = sigmoid(z) = 1 / (1 + e^(-z))

A positive weight pushes the message towards spam; a negative weight pushes it
towards not spam.  Training minimises binary cross-entropy with gradient
descent/L-BFGS.  The vectorizer is fitted inside the pipeline, so IDF values
come from the training split only.
"""

from __future__ import annotations

import inspect

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import MIN_DOCUMENT_FREQUENCY, RANDOM_STATE, SPAM, TOKEN_PATTERN
from classifiers.base import BaseSpamClassifier


class LogisticRegressionClassifier(BaseSpamClassifier):
    kind = "logistic_regression"
    display_name = "Logistic Regression"
    feature_type = "TF-IDF"
    summary = (
        "Combines TF-IDF feature weights into a logit, applies the sigmoid "
        "function and uses the resulting spam probability."
    )

    def __init__(self, C: float = 1.0, max_iter: int = 3000) -> None:
        super().__init__()
        self.C = C
        self.max_iter = max_iter

        # scikit-learn 1.10 renamed the explicit inverse-regularisation
        # parameter C to alpha (alpha = 1/C).  Inspecting the signature keeps
        # this teaching project compatible with both older and newer versions.
        params = inspect.signature(LogisticRegression).parameters
        solver_kwargs = {
            "solver": "lbfgs",
            "max_iter": self.max_iter,
            "random_state": RANDOM_STATE,
        }
        if "alpha" in params:
            solver_kwargs["alpha"] = 1.0 / self.C
        else:
            solver_kwargs["C"] = self.C
        self._uses_alpha = "alpha" in params

        self.pipeline = Pipeline(
            steps=[
                (
                    "vectorizer",
                    TfidfVectorizer(
                        lowercase=True,
                        token_pattern=TOKEN_PATTERN,
                        ngram_range=(1, 1),
                        min_df=MIN_DOCUMENT_FREQUENCY,
                        norm="l2",
                        use_idf=True,
                        smooth_idf=True,
                        sublinear_tf=False,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(**solver_kwargs),
                ),
            ]
        )

    def get_linear_components(self) -> tuple[np.ndarray, float]:
        """Return (weights, bias) for the spam-positive direction.

        In binary Logistic Regression the fitted coefficients refer to
        classes_[1].  Our label order is ['not spam', 'spam'], so a positive
        coefficient is evidence for spam.
        """
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted.")
        classifier = self.pipeline.named_steps["classifier"]
        weights = np.asarray(classifier.coef_).reshape(-1).astype(float)
        bias = float(np.asarray(classifier.intercept_).reshape(-1)[0])
        classes = list(self.pipeline.classes_)
        if classes.index(SPAM) != 1:
            weights = -weights
            bias = -bias
        return weights, bias

    def get_hyperparameters(self) -> dict:
        return {
            "C": self.C,
            "solver": "lbfgs",
            "max_iter": self.max_iter,
            "vectorizer": "TfidfVectorizer",
            "norm": "l2",
            "min_df": MIN_DOCUMENT_FREQUENCY,
            "random_state": RANDOM_STATE,
            "backend_regularisation_param": "alpha=1/C" if self._uses_alpha else "C",
        }
