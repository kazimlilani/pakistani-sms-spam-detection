"""Application service: load fitted models once and answer predictions.

The Flask routes stay small; this class owns the expensive work:
  * load the three joblib pipelines
  * train them automatically if no saved models exist
  * reload saved models/metrics when evaluate_models.py has rewritten them
  * call the actual Python model and the explanation helper
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from classifiers import MODEL_REGISTRY
from config import METADATA_FILE, MODEL_FILES, MODEL_ORDER, ensure_directories


class ModelService:
    """Thread-safe, lazy model loader shared by all API requests."""

    def __init__(self) -> None:
        self._models: dict = {}
        self._metadata: dict | None = None
        self._lock = threading.RLock()
        self._loaded = False
        self._disk_stamps: dict[str, tuple[int, int]] = {}

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _models_on_disk(self) -> bool:
        return all(path.exists() for path in MODEL_FILES.values()) and METADATA_FILE.exists()

    def _current_disk_stamps(self) -> dict[str, tuple[int, int]]:
        """Fingerprint saved models + metadata so a re-evaluation is noticed."""
        paths = [METADATA_FILE, *MODEL_FILES.values()]
        stamps: dict[str, tuple[int, int]] = {}
        for path in paths:
            if path.exists():
                stat = path.stat()
                stamps[str(path)] = (stat.st_mtime_ns, stat.st_size)
        return stamps

    def _load_from_disk(self) -> None:
        for key in MODEL_ORDER:
            self._models[key] = MODEL_REGISTRY[key].load(MODEL_FILES[key])
        self._metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
        self._disk_stamps = self._current_disk_stamps()
        self._loaded = True

    def ensure_loaded(self) -> None:
        """Load saved models; automatically reload if evaluate_models ran again."""
        with self._lock:
            if self._loaded:
                if self._models_on_disk() and self._current_disk_stamps() != self._disk_stamps:
                    self._load_from_disk()
                return
            ensure_directories()
            if self._models_on_disk():
                self._load_from_disk()
                return

            # First run (or deleted models): train with the exact same script
            # the teacher can run manually.  This keeps the dashboard and the
            # CLI evaluation consistent.
            from evaluate_models import run_evaluation

            run_evaluation(verbose=False)
            self._load_from_disk()

    @property
    def is_ready(self) -> bool:
        return self._loaded

    def get_metadata(self, refresh: bool = False) -> dict:
        """Return evaluation metadata, optionally forcing a disk reload.

        Changes written by evaluate_models.py are also detected automatically
        on normal requests through the file fingerprint check.
        """
        self.ensure_loaded()
        if refresh and self._models_on_disk():
            with self._lock:
                self._load_from_disk()
        return self._metadata or {}

    def get_models(self) -> list[dict]:
        metadata = self.get_metadata()
        results = []
        for key in MODEL_ORDER:
            model_meta = metadata.get("models", {}).get(key, {})
            results.append(
                {
                    "key": key,
                    "display_name": model_meta.get("display_name", MODEL_REGISTRY[key].display_name),
                    "feature_type": model_meta.get("feature_type", MODEL_REGISTRY[key].feature_type),
                    "summary": model_meta.get("summary", MODEL_REGISTRY[key].summary),
                    "hyperparameters": model_meta.get("hyperparameters", {}),
                    "metrics": {
                        name: model_meta.get(name)
                        for name in (
                            "train_accuracy",
                            "validation_accuracy",
                            "cv_accuracy_mean",
                            "cv_accuracy_std",
                            "test_accuracy",
                            "precision",
                            "recall",
                            "f1",
                        )
                    },
                    "confusion_matrix": model_meta.get("confusion_matrix"),
                }
            )
        return results

    # ------------------------------------------------------------------
    # Current-message TF-IDF vector
    # ------------------------------------------------------------------
    def _tfidf_keys(self) -> list[str]:
        return [
            key
            for key in MODEL_ORDER
            if key in self._models and self._models[key].feature_type == "TF-IDF"
        ]

    def _build_tfidf_message_vector(self, message: str) -> dict:
        """Return the fitted TfidfVectorizer vector for one message.

        The returned record contains all vocabulary coordinates (zeros
        included) plus the non-zero entries used by the x/y plot.
        """
        tfidf_keys = self._tfidf_keys()
        if not tfidf_keys:
            raise RuntimeError("No fitted TF-IDF model is available.")

        reference_key = tfidf_keys[0]
        reference_model = self._models[reference_key]
        reference_vectorizer = reference_model.pipeline.named_steps["vectorizer"]
        vocabulary = dict(reference_vectorizer.vocabulary_)
        terms_by_index: list[str | None] = [None] * len(vocabulary)
        for term, index in vocabulary.items():
            terms_by_index[int(index)] = str(term)

        dense = np.asarray(
            reference_vectorizer.transform([message]).todense(),
            dtype=float,
        ).ravel()
        idf_values = np.asarray(reference_vectorizer.idf_, dtype=float)
        weights_by_key = {
            key: np.asarray(
                self._models[key].get_linear_components()[0],
                dtype=float,
            )
            for key in tfidf_keys
        }
        reference_idf = idf_values
        shared_across_models = True
        for key in tfidf_keys[1:]:
            vectorizer = self._models[key].pipeline.named_steps["vectorizer"]
            vector_idf = np.asarray(vectorizer.idf_, dtype=float)
            if (
                dict(vectorizer.vocabulary_) != vocabulary
                or vector_idf.shape != reference_idf.shape
                or not np.allclose(vector_idf, reference_idf)
            ):
                shared_across_models = False

        entries = []
        active_features = []
        for index, term in enumerate(terms_by_index):
            if term is None:
                continue
            value = float(dense[index])
            entries.append(
                {
                    "index": int(index),
                    "term": term,
                    "value": round(value, 8),
                }
            )
            if value != 0.0:
                row = {
                    "index": int(index),
                    "term": term,
                    "idf": round(float(idf_values[index]), 8),
                    "tfidf": round(value, 8),
                }
                for key in tfidf_keys:
                    row[f"{key}_weight"] = round(float(weights_by_key[key][index]), 8)
                active_features.append(row)

        fitted_rows = int(getattr(reference_model, "train_size", 0) or 0)
        fitted_on = (
            f"{fitted_rows} train + validation messages only "
            "(test, supplementary challenge and unlabeled rows are excluded)"
            if fitted_rows
            else "training split only (test, supplementary challenge and unlabeled rows are excluded)"
        )
        return {
            "message": message,
            "vectorizer": type(reference_vectorizer).__name__,
            "vocabulary_size": len(entries),
            "vector_shape": [1, len(entries)],
            "nonzero_count": len(active_features),
            "zero_count": len(entries) - len(active_features),
            "l2_norm": round(float(np.linalg.norm(dense)), 8),
            "models": [
                {
                    "key": key,
                    "display_name": MODEL_REGISTRY[key].display_name,
                    "weight_column": f"{key}_weight",
                }
                for key in tfidf_keys
            ],
            "shared_across_models": bool(shared_across_models),
            "axis_labels": {
                "x": "Vocabulary feature index (j)",
                "y": "TF-IDF value x_j (L2-normalised)",
            },
            "fitted_on": fitted_on,
            "entries": entries,
            "active_features": active_features,
        }

    def get_tfidf_message_vector(self, message: str) -> dict:
        self.ensure_loaded()
        with self._lock:
            return self._build_tfidf_message_vector(message)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, message: str, model_keys: list[str] | None = None) -> dict:
        """Run the selected real classifiers and return their explanations."""
        self.ensure_loaded()
        keys = list(model_keys or MODEL_ORDER)
        unknown = [key for key in keys if key not in self._models]
        if unknown:
            raise ValueError(f"Unknown model key(s): {unknown}")

        started = time.perf_counter()
        predictions = {}
        with self._lock:
            for key in keys:
                explanation = self._models[key].explain(message)
                predictions[key] = {
                    "model_key": key,
                    "display_name": explanation["display_name"],
                    "feature_type": explanation["feature_type"],
                    "label": explanation["label"],
                    "confidence": explanation["confidence"],
                    "probabilities": explanation["probabilities"],
                    "explanation": explanation,
                }
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        with self._lock:
            tfidf_message_vector = self._build_tfidf_message_vector(message)
        return {
            "message": message,
            "model_order": keys,
            "predictions": predictions,
            "tfidf_message_vector": tfidf_message_vector,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    # ------------------------------------------------------------------
    # Unlabelled batch results (optional dashboard endpoint)
    # ------------------------------------------------------------------
    def get_unlabeled_predictions(self) -> list[dict] | None:
        """Read the prediction-only batch CSV produced by evaluate_models.py."""
        import pandas as pd

        from config import OUTPUT_DIR

        path = OUTPUT_DIR / "unlabeled_predictions.csv"
        if not path.exists():
            return None
        frame = pd.read_csv(path, encoding="utf-8-sig")
        return frame.to_dict(orient="records")


# A single service instance is enough for a local teaching app.
model_service = ModelService()
