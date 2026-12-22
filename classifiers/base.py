"""Shared interface for every spam classifier.

Each concrete model owns a scikit-learn `Pipeline`:

    text  ->  vectorizer (BoW / TF-IDF)  ->  classifier  ->  label

Keeping the interface identical lets the evaluation script, the Flask API and
the classroom demo use all three models in exactly the same way:
    model.train_model(texts, labels)
    model.predict([text])       -> label + confidence percentage
    model.explain(text)         -> full teaching trace
"""

from __future__ import annotations

from abc import ABC
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline


class BaseSpamClassifier(ABC):
    """Common lifecycle and prediction code for all three models."""

    kind: str
    display_name: str
    feature_type: str
    summary: str

    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None
        self.train_size: int = 0
        self.classes_: list[str] = []
        self.training_seconds: float = 0.0

    # ------------------------------------------------------------------
    # Training and prediction
    # ------------------------------------------------------------------
    def train_model(self, texts, labels) -> "BaseSpamClassifier":
        """Fit the whole pipeline on training text only.

        Vectorizer fitting happens inside this call, which is the key to
        preventing data leakage: vocabulary, IDF weights and model parameters
        all see the same training rows and nothing else.
        """
        if self.pipeline is None:
            raise RuntimeError("Subclass must create self.pipeline in __init__.")
        import time

        started = time.perf_counter()
        self.pipeline.fit(list(texts), list(labels))
        self.training_seconds = time.perf_counter() - started
        self.train_size = len(list(texts))
        self.classes_ = [str(label) for label in self.pipeline.classes_]
        return self

    def _probability_dicts(self, texts) -> list[dict[str, float]]:
        if self.pipeline is None:
            raise RuntimeError("Call train_model() or load() first.")
        probabilities = self.pipeline.predict_proba(list(texts))
        classes = [str(label) for label in self.pipeline.classes_]
        rows: list[dict[str, float]] = []
        for row in probabilities:
            rows.append({label: float(score) for label, score in zip(classes, row)})
        return rows

    def predict(self, texts) -> list[dict]:
        """Return the label and confidence percentage for each message.

        The confidence is 100 × the probability of the winning class.
        For Linear SVM this is a calibrated probability, not the raw margin.
        """
        texts = list(texts)
        probability_rows = self._probability_dicts(texts)
        results = []
        for probabilities in probability_rows:
            label = max(probabilities, key=probabilities.get)
            results.append(
                {
                    "label": label,
                    "confidence": round(probabilities[label] * 100.0, 2),
                    "probabilities": {
                        name: round(value, 6)
                        for name, value in probabilities.items()
                    },
                }
            )
        return results

    def predict_one(self, text: str) -> dict:
        return self.predict([text])[0]

    # ------------------------------------------------------------------
    # Explanation
    # ------------------------------------------------------------------
    def explain(self, text: str) -> dict[str, Any]:
        """Delegate the teaching trace to the shared explainer module."""
        from explainer import explain_classifier

        return explain_classifier(self, text)

    # ------------------------------------------------------------------
    # Introspection used by explainer.py
    # ------------------------------------------------------------------
    def get_linear_components(self) -> tuple[np.ndarray, float]:
        """Return (weights, bias) with positive weights pointing to spam.

        Implemented by Logistic Regression and Linear SVM. Naive Bayes uses
        word likelihoods instead of a single linear weight vector.
        """
        raise NotImplementedError(f"{self.display_name} is not a linear model.")

    def get_hyperparameters(self) -> dict:
        return {}

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        if self.pipeline is None:
            raise RuntimeError("Cannot save an unfitted model.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "kind": self.kind,
                "display_name": self.display_name,
                "pipeline": self.pipeline,
                "train_size": self.train_size,
                "training_seconds": self.training_seconds,
                "hyperparameters": self.get_hyperparameters(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "BaseSpamClassifier":
        payload = joblib.load(path)
        model = cls()
        model.pipeline = payload["pipeline"]
        model.train_size = int(payload.get("train_size", 0))
        model.training_seconds = float(payload.get("training_seconds", 0.0))
        model.classes_ = [str(label) for label in model.pipeline.classes_]
        return model

    # ------------------------------------------------------------------
    # Presentation helpers
    # ------------------------------------------------------------------
    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "display_name": self.display_name,
            "feature_type": self.feature_type,
            "summary": self.summary,
            "hyperparameters": self.get_hyperparameters(),
            "train_size": self.train_size,
            "training_seconds": round(self.training_seconds, 4),
        }
