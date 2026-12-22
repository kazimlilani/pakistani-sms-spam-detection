"""Linear Support Vector Machine with calibrated confidence.

Lecture explanation
-------------------
A linear SVM learns a boundary

       f(x) = w . x + b

and classifies spam when f(x) > 0.  Training minimises hinge loss plus an L2
penalty:

       L = max(0, 1 - y * f(x)) + lambda * ||w||^2 / 2

The raw SVM score is a distance from the boundary, not a probability.  The
lecture asks for a comparable confidence percentage, so we wrap LinearSVC in
CalibratedClassifierCV(method="sigmoid").  The probability that the web app
shows is the calibrated estimate.  The explanation panel also shows the raw
decision score, margin and feature pushes.

The vectorizer is inside the pipeline, which prevents IDF leakage.
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import MIN_DOCUMENT_FREQUENCY, RANDOM_STATE, SPAM, TOKEN_PATTERN
from classifiers.base import BaseSpamClassifier


class LinearSVMClassifier(BaseSpamClassifier):
    kind = "linear_svm"
    display_name = "Linear SVM"
    feature_type = "TF-IDF"
    summary = (
        "Finds a maximum-margin linear boundary with hinge loss and L2 "
        "regularisation; sigmoid calibration converts its margin to confidence."
    )

    def __init__(self, C: float = 1.0, max_iter: int = 5000, calibration_folds: int = 3) -> None:
        super().__init__()
        self.C = C
        self.max_iter = max_iter
        self.calibration_folds = calibration_folds
        self._calibration_cv = StratifiedKFold(
            n_splits=self.calibration_folds,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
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
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=self.C,
                            loss="hinge",
                            dual=True,
                            max_iter=self.max_iter,
                            random_state=RANDOM_STATE,
                        ),
                        method="sigmoid",
                        cv=self._calibration_cv,
                        ensemble=False,
                    ),
                ),
            ]
        )

    def get_linear_components(self) -> tuple[np.ndarray, float]:
        """Return an averaged linear weight vector and bias for explanations.

        With ensemble=False, CalibratedClassifierCV fits one base LinearSVC on
        the full training set and learns a calibration curve around it, so the
        explanation uses that exact fitted estimator.  The fallback averages
        the fold estimators if a future scikit-learn version changes the
        internal attribute name.
        """
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted.")
        calibrated = self.pipeline.named_steps["classifier"]
        calibrated_models = getattr(calibrated, "calibrated_classifiers_", [])
        coefs = []
        intercepts = []
        for calibrated_model in calibrated_models:
            estimator = getattr(calibrated_model, "estimator", None)
            if estimator is None:
                estimator = getattr(calibrated_model, "base_estimator", None)
            if estimator is not None and hasattr(estimator, "coef_"):
                coefs.append(np.asarray(estimator.coef_).reshape(-1))
                intercepts.append(float(np.asarray(estimator.intercept_).reshape(-1)[0]))

        if not coefs:
            # Last-resort path for internals that expose only a single fitted
            # linear estimator on the calibration wrapper.
            estimator = getattr(calibrated, "estimator", None)
            if estimator is not None and hasattr(estimator, "coef_"):
                coefs.append(np.asarray(estimator.coef_).reshape(-1))
                intercepts.append(float(np.asarray(estimator.intercept_).reshape(-1)[0]))
        if not coefs:
            raise RuntimeError(
                "Could not read LinearSVC coefficients from the calibrated classifier. "
                "Inspect sklearn.calibration.CalibratedClassifierCV.calibrated_classifiers_."
            )

        weights = np.mean(np.vstack(coefs), axis=0)
        bias = float(np.mean(intercepts))
        if list(self.pipeline.classes_).index(SPAM) != 1:
            weights = -weights
            bias = -bias
        return weights, bias

    def get_hyperparameters(self) -> dict:
        return {
            "C": self.C,
            "loss": "hinge",
            "penalty": "l2",
            "dual": True,
            "max_iter": self.max_iter,
            "calibration": "sigmoid",
            "calibration_folds": self.calibration_folds,
            "vectorizer": "TfidfVectorizer",
            "min_df": MIN_DOCUMENT_FREQUENCY,
            "random_state": RANDOM_STATE,
        }
