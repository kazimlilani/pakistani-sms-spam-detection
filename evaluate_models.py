"""Train, cross-validate, test and save all three classifiers.

Run from this folder:

    .venv\\Scripts\\python.exe evaluate_models.py

Workflow implemented here
-------------------------
1. Load and validate the 100 labelled and 50 unlabelled CSV files.
2. Make one stratified 60/20/20 split with random_state=42.
3. Fit each model on the 60 training messages and score validation.
4. Run 5-fold stratified cross-validation on the 80 train+validation rows.
5. Refit each model on all 80 non-test rows and score the untouched test set.
6. Save the final pipelines, metrics JSON, comparison CSV and unlabelled
   predictions CSV.

The vectorizer lives inside every scikit-learn Pipeline.  It is therefore
fitted only on the rows used for that particular fit or CV fold.  The test
messages are never used for vocabulary, IDF values, calibration or tuning.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from classifiers import MODEL_REGISTRY
from config import (
    CV_FOLDS,
    LABELED_CSV,
    METADATA_FILE,
    MODEL_FILES,
    MODEL_ORDER,
    MODEL_DIR,
    NOT_SPAM,
    OUTPUT_DIR,
    RANDOM_STATE,
    SPAM,
    SUPPLEMENTARY_TEST_CSV,
    UNLABELED_CSV,
    ensure_directories,
)
from data_loader import (
    DatasetSplit,
    describe_dataset,
    load_datasets,
    load_supplementary_test_data,
    print_dataset_report,
    split_labeled_data,
)


def _prediction_labels(model, texts) -> list[str]:
    """Use the fitted pipeline directly to obtain predicted labels."""
    return list(model.pipeline.predict(list(texts)))


def _classification_metrics(actual, predicted) -> dict:
    """Evaluation metrics from actual spam/not-spam predictions.

    Spam is the positive class.  Scikit-learn supplies accuracy, precision,
    recall, F1 and the confusion matrix; error count/rate follow directly from
    the confusion matrix.  Every division is guarded for an empty test set.
    """
    if len(actual) == 0:
        # Safe behaviour for an empty evaluation set: nothing to divide by.
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "confusion_matrix": {"tp": 0, "fn": 0, "fp": 0, "tn": 0},
            "test_rows": 0,
            "total_predictions": 0,
            "correct_predictions": 0,
            "errors": 0,
            "error_rate": 0.0,
            "actual_spam": 0,
            "actual_not_spam": 0,
            "predicted_spam": 0,
            "predicted_not_spam": 0,
        }

    labels = [SPAM, NOT_SPAM]
    matrix = confusion_matrix(actual, predicted, labels=labels)
    tp = int(matrix[0, 0])
    fn = int(matrix[0, 1])
    fp = int(matrix[1, 0])
    tn = int(matrix[1, 1])
    total = tp + fn + fp + tn
    errors = fp + fn
    accuracy_value = float(accuracy_score(actual, predicted)) if total else 0.0
    return {
        "accuracy": accuracy_value,
        "precision": float(precision_score(actual, predicted, pos_label=SPAM, zero_division=0)),
        "recall": float(recall_score(actual, predicted, pos_label=SPAM, zero_division=0)),
        "f1": float(f1_score(actual, predicted, pos_label=SPAM, zero_division=0)),
        "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "test_rows": int(len(actual)),
        "total_predictions": int(total),
        "correct_predictions": int(tp + tn),
        "errors": int(errors),
        "error_rate": float(errors / total) if total else 0.0,
        "actual_spam": int(tp + fn),
        "actual_not_spam": int(fp + tn),
        "predicted_spam": int(tp + fp),
        "predicted_not_spam": int(fn + tn),
    }


def _rounded_pct(value: float) -> float:
    """Return a metric fraction as a percentage rounded for display records."""
    return round(float(value) * 100.0, 2)


def _error_type(actual_label: str, predicted_label: str) -> str:
    """Classify one wrong prediction as FP or FN; empty string when correct."""
    if actual_label == predicted_label:
        return ""
    return "False Negative" if actual_label == SPAM else "False Positive"


def _confusion_cell(actual_label: str, predicted_label: str) -> str:
    """Return TP, FN, FP or TN for one labeled prediction."""
    actual_spam = actual_label == SPAM
    predicted_spam = predicted_label == SPAM
    if actual_spam and predicted_spam:
        return "TP"
    if actual_spam and not predicted_spam:
        return "FN"
    if not actual_spam and predicted_spam:
        return "FP"
    return "TN"


def _round_metrics(metrics: dict) -> dict:
    rounded = {}
    for key, value in metrics.items():
        if isinstance(value, float):
            rounded[key] = round(value, 6)
        else:
            rounded[key] = value
    return rounded


def _vectorizer_feature_count(model) -> int:
    vectorizer = model.pipeline.named_steps["vectorizer"]
    return int(len(vectorizer.get_feature_names_out()))


def _tfidf_vocabulary_record(models: dict, fitted_rows: int) -> dict:
    """Capture the complete fitted TfidfVectorizer vocabulary and IDF vector.

    Logistic Regression and Linear SVM use identical TfidfVectorizer settings
    and are fitted on the same 80 train+validation rows, so their vocabulary_
    dictionaries and idf_ arrays match.  The record includes every feature in
    column-index order with its IDF value and both learned linear weights.
    """
    tfidf_keys = [
        key
        for key in MODEL_ORDER
        if models[key].feature_type == "TF-IDF"
    ]
    if not tfidf_keys:
        return {}

    reference_key = tfidf_keys[0]
    reference_vectorizer = models[reference_key].pipeline.named_steps["vectorizer"]
    reference_vocabulary = dict(reference_vectorizer.vocabulary_)
    reference_idf = np.asarray(reference_vectorizer.idf_, dtype=float)

    terms_by_index: list[str | None] = [None] * len(reference_vocabulary)
    for term, index in reference_vocabulary.items():
        terms_by_index[int(index)] = str(term)

    weights_by_key: dict[str, np.ndarray] = {}
    shared_across_models = True
    for key in tfidf_keys:
        vectorizer = models[key].pipeline.named_steps["vectorizer"]
        vocabulary = dict(vectorizer.vocabulary_)
        idf_values = np.asarray(vectorizer.idf_, dtype=float)
        if (
            vocabulary != reference_vocabulary
            or idf_values.shape != reference_idf.shape
            or not np.allclose(idf_values, reference_idf)
        ):
            shared_across_models = False
        weights, _ = models[key].get_linear_components()
        weights_by_key[key] = np.asarray(weights, dtype=float)

    rows = []
    for index, term in enumerate(terms_by_index):
        if term is None:
            continue
        row = {
            "index": int(index),
            "term": term,
            "idf": round(float(reference_idf[index]), 8),
        }
        for key in tfidf_keys:
            row[f"{key}_weight"] = round(float(weights_by_key[key][index]), 8)
        rows.append(row)

    params = reference_vectorizer.get_params()
    ngram_range = list(params.get("ngram_range", (1, 1)))
    return {
        "vectorizer": type(reference_vectorizer).__name__,
        "vocabulary_size": int(len(rows)),
        "models": [
            {
                "key": key,
                "display_name": MODEL_REGISTRY[key].display_name,
                "weight_column": f"{key}_weight",
            }
            for key in tfidf_keys
        ],
        "model_keys": tfidf_keys,
        "shared_across_models": bool(shared_across_models),
        "parameters": {
            "lowercase": bool(params.get("lowercase", True)),
            "token_pattern": str(params.get("token_pattern", "")),
            "ngram_range": [int(ngram_range[0]), int(ngram_range[1])],
            "min_df": params.get("min_df", 1),
            "norm": params.get("norm", "l2"),
            "use_idf": bool(params.get("use_idf", True)),
            "smooth_idf": bool(params.get("smooth_idf", True)),
            "sublinear_tf": bool(params.get("sublinear_tf", False)),
        },
        "idf_formula": "idf(t) = ln((1 + n_documents) / (1 + df(t))) + 1",
        "idf_min": round(float(reference_idf.min()), 8),
        "idf_max": round(float(reference_idf.max()), 8),
        "fitted_on": (
            f"{fitted_rows} train + validation messages only "
            "(test, supplementary challenge and unlabeled rows are excluded)"
        ),
        "rows": rows,
    }


def _save_unlabeled_predictions(models: dict, unlabeled: pd.DataFrame) -> pd.DataFrame:
    """Predict the 50 unlabelled messages without ever attaching a label."""
    output = pd.DataFrame({"id": np.arange(1, len(unlabeled) + 1), "message": unlabeled["message"]})
    label_columns = []
    for key in MODEL_ORDER:
        predictions = models[key].predict(unlabeled["message"].tolist())
        values = [row["label"] for row in predictions]
        confidences = [row["confidence"] for row in predictions]
        output[f"{key}_label"] = values
        output[f"{key}_confidence_pct"] = confidences
        label_columns.append(f"{key}_label")

    spam_votes = (output[label_columns] == SPAM).sum(axis=1)
    output["spam_votes"] = spam_votes.astype(int)
    output["majority_vote"] = np.where(spam_votes >= 2, SPAM, NOT_SPAM)
    output["agreement"] = np.where(
        (spam_votes == 0) | (spam_votes == len(label_columns)),
        "unanimous",
        "models disagree",
    )
    output.to_csv(OUTPUT_DIR / "unlabeled_predictions.csv", index=False, encoding="utf-8-sig")
    return output


def run_evaluation(verbose: bool = True) -> dict:
    """Execute the complete evaluation and persist all artefacts."""
    ensure_directories()
    labeled, unlabeled = load_datasets()
    split: DatasetSplit = split_labeled_data(labeled)
    supplementary_test = load_supplementary_test_data(
        labeled=labeled,
        unlabeled=unlabeled,
    )
    if verbose:
        print_dataset_report(labeled, unlabeled, split)
        if len(supplementary_test):
            print(
                f"Supplementary labeled evaluation records: {len(supplementary_test)} "
                "(added to the evaluation set only; never used for training/CV)\n"
            )

    train_texts = split.train_texts
    train_labels = split.train_labels
    validation_texts = split.validation_texts
    validation_labels = split.validation_labels
    # Evaluation records = original held-out test split + supplementary labeled
    # challenge records.  Training, CV, vocabulary, IDF and calibration never see
    # any of these rows.
    test_texts = split.test_texts + supplementary_test["message"].tolist()
    test_labels = split.test_labels + supplementary_test["label"].tolist()
    test_sources = (
        ["held-out test split"] * len(split.test)
        + ["supplementary labeled challenge"] * len(supplementary_test)
    )
    train_validation_texts = train_texts + validation_texts
    train_validation_labels = train_labels + validation_labels

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = {}
    model_results = {}
    nb_test_prediction_rows: list[dict] = []
    nb_misclassified_rows: list[dict] = []

    if verbose:
        print("=" * 72)
        print("TRAINING AND EVALUATION")
        print("=" * 72)
        print("All vectorizers are fitted inside each pipeline (no leakage).\n")

    for key in MODEL_ORDER:
        spec = MODEL_REGISTRY[key]
        fitted = spec()
        fitted.train_model(train_texts, train_labels)

        train_predictions = _prediction_labels(fitted, train_texts)
        validation_predictions = _prediction_labels(fitted, validation_texts)
        train_accuracy = float(accuracy_score(train_labels, train_predictions))
        validation_accuracy = float(accuracy_score(validation_labels, validation_predictions))

        # The estimator is cloned by cross_val_score; the vectorizer is fitted
        # separately inside every fold, so no fold sees another fold's vocab.
        # cross_val_score expects a scikit-learn estimator.  A fresh wrapper's
        # pipeline is unfitted; cloning/fitting it inside each fold keeps the
        # vectorizer strictly inside that fold as well.
        cv_scores = cross_val_score(
            spec().pipeline,
            train_validation_texts,
            train_validation_labels,
            cv=cv,
            scoring="accuracy",
        )

        # Refit on train + validation after validation/CV.  The 20 test rows
        # remain completely unseen until this final measurement.
        final_model = spec()
        final_model.train_model(train_validation_texts, train_validation_labels)
        test_prediction_objects = final_model.predict(test_texts)
        test_predictions = [prediction["label"] for prediction in test_prediction_objects]
        test_metrics = _classification_metrics(test_labels, test_predictions)
        final_model.save(MODEL_FILES[key])
        models[key] = final_model

        result = {
            "key": key,
            "display_name": spec.display_name,
            "feature_type": spec.feature_type,
            "summary": spec.summary,
            "hyperparameters": final_model.get_hyperparameters(),
            "train_accuracy": round(train_accuracy, 6),
            "validation_accuracy": round(validation_accuracy, 6),
            "cv_accuracy_mean": round(float(np.mean(cv_scores)), 6),
            "cv_accuracy_std": round(float(np.std(cv_scores)), 6),
            "cv_folds": [round(float(score), 6) for score in cv_scores],
            "test_accuracy": round(test_metrics["accuracy"], 6),
            "precision": round(test_metrics["precision"], 6),
            "recall": round(test_metrics["recall"], 6),
            "f1": round(test_metrics["f1"], 6),
            "errors": test_metrics["errors"],
            "error_rate": round(test_metrics["error_rate"], 6),
            "confusion_matrix": test_metrics["confusion_matrix"],
            "test_rows": test_metrics["test_rows"],
            "total_predictions": test_metrics["total_predictions"],
            "correct_predictions": test_metrics["correct_predictions"],
            "actual_spam": test_metrics["actual_spam"],
            "actual_not_spam": test_metrics["actual_not_spam"],
            "predicted_spam": test_metrics["predicted_spam"],
            "predicted_not_spam": test_metrics["predicted_not_spam"],
            "feature_count": _vectorizer_feature_count(final_model),
            "training_seconds": round(final_model.training_seconds, 4),
        }
        model_results[key] = result

        if key == "naive_bayes":
            nb_test_prediction_rows = [
                {
                    "test_row": index + 1,
                    "message": message,
                    "actual_label": actual,
                    "predicted_label": prediction["label"],
                    "confidence_pct": prediction["confidence"],
                    "correct": prediction["label"] == actual,
                    "error_type": _error_type(actual, prediction["label"]),
                    "marked_incorrect": prediction["label"] != actual,
                    "confusion_cell": _confusion_cell(actual, prediction["label"]),
                    "record_source": source,
                }
                for index, (message, actual, prediction, source) in enumerate(
                    zip(test_texts, test_labels, test_prediction_objects, test_sources)
                )
            ]
            nb_misclassified_rows = [
                row for row in nb_test_prediction_rows if not row["correct"]
            ]

        if verbose:
            print(f"{spec.display_name}")
            print(f"  train accuracy      : {train_accuracy:.4f}")
            print(f"  validation accuracy : {validation_accuracy:.4f}")
            print(
                f"  5-fold CV accuracy  : {np.mean(cv_scores):.4f} "
                f"(+/- {np.std(cv_scores):.4f})"
            )
            print(f"  final test accuracy : {test_metrics['accuracy']:.4f}")
            print(
                f"  precision/recall/F1 : {test_metrics['precision']:.4f} / "
                f"{test_metrics['recall']:.4f} / {test_metrics['f1']:.4f}"
            )
            print(
                f"  errors/error rate   : {test_metrics['errors']} "
                f"({test_metrics['error_rate'] * 100:.2f}%)"
            )
            print(f"  confusion matrix    : {test_metrics['confusion_matrix']}")
            print(f"  vocabulary features : {result['feature_count']}")
            print(f"  fit time            : {final_model.training_seconds:.3f}s\n")

    generated_at = datetime.now(timezone.utc).isoformat()
    nb_result = model_results["naive_bayes"]
    nb_cm = nb_result["confusion_matrix"]
    nb_tp, nb_fn, nb_fp, nb_tn = nb_cm["tp"], nb_cm["fn"], nb_cm["fp"], nb_cm["tn"]

    # Dedicated Naive Bayes evaluation record used by the dashboard's
    # Evaluation Metrics section.  Every value comes from the held-out test
    # predictions above; the 50 unlabelled messages are never consulted.
    original_test_rows = len(split.test)
    supplementary_test_rows = len(supplementary_test)
    evaluation_data_description = (
        f"{len(test_texts)} labeled evaluation records: {original_test_rows} original held-out test split "
        f"+ {supplementary_test_rows} supplementary labeled challenge messages "
        "(none used for training, CV, vocabulary, IDF or calibration)"
    )
    naive_bayes_evaluation = {
        "model_key": "naive_bayes",
        "display_name": "Naive Bayes",
        "evaluation_data": evaluation_data_description,
        "evaluation_set": {
            "original_test_rows": original_test_rows,
            "supplementary_test_rows": supplementary_test_rows,
            "total_evaluation_rows": int(len(test_texts)),
        },
        "unlabeled_data_used_for_metrics": False,
        "positive_class": SPAM,
        "test_rows": nb_result["test_rows"],
        "total_predictions": nb_result["total_predictions"],
        "correct_predictions": nb_result["correct_predictions"],
        "accuracy": nb_result["test_accuracy"],
        "precision": nb_result["precision"],
        "recall": nb_result["recall"],
        "f1": nb_result["f1"],
        "errors": nb_result["errors"],
        "error_rate": nb_result["error_rate"],
        "metrics_pct": {
            "accuracy": _rounded_pct(nb_result["test_accuracy"]),
            "precision": _rounded_pct(nb_result["precision"]),
            "recall": _rounded_pct(nb_result["recall"]),
            "f1": _rounded_pct(nb_result["f1"]),
            "error_rate": _rounded_pct(nb_result["error_rate"]),
        },
        "confusion_matrix": {"tp": nb_tp, "tn": nb_tn, "fp": nb_fp, "fn": nb_fn},
        "counts": {
            "actual_spam": nb_result["actual_spam"],
            "actual_not_spam": nb_result["actual_not_spam"],
            "predicted_spam": nb_result["predicted_spam"],
            "predicted_not_spam": nb_result["predicted_not_spam"],
        },
        "misclassified_count": len(nb_misclassified_rows),
        "false_positive_count": nb_fp,
        "false_negative_count": nb_fn,
        "misclassified_messages": nb_misclassified_rows,
        "test_predictions": nb_test_prediction_rows,
        "formulas": {
            "accuracy": "(TP + TN) / Total Predictions",
            "precision": "TP / (TP + FP)",
            "recall": "TP / (TP + FN)",
            "f1": "2 * (Precision * Recall) / (Precision + Recall)",
            "errors": "FP + FN",
            "error_rate": "(Errors / Total Predictions) * 100",
        },
        "sklearn_functions": {
            "accuracy": "sklearn.metrics.accuracy_score",
            "precision": "sklearn.metrics.precision_score(pos_label='spam', zero_division=0)",
            "recall": "sklearn.metrics.recall_score(pos_label='spam', zero_division=0)",
            "f1": "sklearn.metrics.f1_score(pos_label='spam', zero_division=0)",
            "confusion_matrix": "sklearn.metrics.confusion_matrix(labels=['spam', 'not spam'])",
        },
        "generated_at": generated_at,
        "random_state": RANDOM_STATE,
    }

    evaluation_methodology = {
        "evaluation_set": (
            f"{len(test_texts)} labeled evaluation records: {original_test_rows} original stratified "
            f"test split + {supplementary_test_rows} supplementary labeled challenge records"
        ),
        "original_test_rows": original_test_rows,
        "supplementary_test_rows": supplementary_test_rows,
        "training_split": "60 train + 20 validation; final pipelines refit on those 80 rows",
        "test_rows_used_for_metrics": int(len(test_texts)),
        "unlabeled_rows_used_for_metrics": 0,
        "random_state": RANDOM_STATE,
        "positive_class": SPAM,
        "library": "scikit-learn",
        "division_by_zero_guard": "precision/recall/F1 use zero_division=0; error rate guarded when total=0",
        "data_leakage_note": (
            "Original test rows and supplementary labeled challenge rows are scored only after all fitting; "
            "neither is used for training, CV, vocabulary, IDF or calibration. Vectorizers live inside each Pipeline."
        ),
    }

    dataset_metadata = describe_dataset(labeled, unlabeled, split)
    dataset_metadata["supplementary_test_records"] = supplementary_test_rows
    tfidf_vocabulary = _tfidf_vocabulary_record(
        models,
        fitted_rows=len(train_validation_texts),
    )
    metadata = {
        "generated_at": generated_at,
        "random_state": RANDOM_STATE,
        "dataset": dataset_metadata,
        "split": split.summary(),
        "cv_folds": CV_FOLDS,
        "models": model_results,
        "model_order": list(MODEL_ORDER),
        "naive_bayes_evaluation": naive_bayes_evaluation,
        "tfidf_vocabulary": tfidf_vocabulary,
        "evaluation_methodology": evaluation_methodology,
        "source_files": {
            "labeled": str(LABELED_CSV),
            "unlabeled": str(UNLABELED_CSV),
            "supplementary_test": str(SUPPLEMENTARY_TEST_CSV),
        },
    }

    comparison = pd.DataFrame(
        [
            {
                "model": row["display_name"],
                "train_accuracy": row["train_accuracy"],
                "validation_accuracy": row["validation_accuracy"],
                "cv_accuracy_mean": row["cv_accuracy_mean"],
                "cv_accuracy_std": row["cv_accuracy_std"],
                "test_accuracy": row["test_accuracy"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "errors": row["errors"],
                "error_rate": row["error_rate"],
                "feature_count": row["feature_count"],
            }
            for row in model_results.values()
        ]
    )
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")

    # Evaluation records that can be inspected or marked in class.
    nb_test_predictions_df = pd.DataFrame(nb_test_prediction_rows)
    nb_test_predictions_df.to_csv(
        OUTPUT_DIR / "naive_bayes_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    nb_misclassified_df = pd.DataFrame(
        nb_misclassified_rows,
        columns=[
            "test_row",
            "message",
            "actual_label",
            "predicted_label",
            "confidence_pct",
            "correct",
            "error_type",
            "marked_incorrect",
            "confusion_cell",
            "record_source",
        ],
    )
    nb_misclassified_df.to_csv(
        OUTPUT_DIR / "naive_bayes_misclassified_messages.csv",
        index=False,
        encoding="utf-8-sig",
    )
    nb_confusion_df = pd.DataFrame(
        [
            {"actual_label": SPAM, "predicted_spam": nb_tp, "predicted_not_spam": nb_fn},
            {"actual_label": NOT_SPAM, "predicted_spam": nb_fp, "predicted_not_spam": nb_tn},
        ]
    )
    nb_confusion_df.to_csv(
        OUTPUT_DIR / "naive_bayes_confusion_matrix.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUTPUT_DIR / "naive_bayes_evaluation.json").write_text(
        json.dumps(naive_bayes_evaluation, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tfidf_vocab_df = pd.DataFrame(tfidf_vocabulary.get("rows", []))
    tfidf_vocab_df.to_csv(
        OUTPUT_DIR / "tfidf_vocabulary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    unlabeled_predictions = _save_unlabeled_predictions(models, unlabeled)
    metadata["artefacts"] = {
        "models": {key: str(path) for key, path in MODEL_FILES.items()},
        "comparison_csv": str(OUTPUT_DIR / "model_comparison.csv"),
        "unlabeled_predictions_csv": str(OUTPUT_DIR / "unlabeled_predictions.csv"),
        "results_json": str(OUTPUT_DIR / "evaluation_results.json"),
        "tfidf_vocabulary_csv": str(OUTPUT_DIR / "tfidf_vocabulary.csv"),
        "supplementary_test_csv": str(SUPPLEMENTARY_TEST_CSV),
        "naive_bayes_evaluation_json": str(OUTPUT_DIR / "naive_bayes_evaluation.json"),
        "naive_bayes_confusion_matrix_csv": str(OUTPUT_DIR / "naive_bayes_confusion_matrix.csv"),
        "naive_bayes_test_predictions_csv": str(OUTPUT_DIR / "naive_bayes_test_predictions.csv"),
        "naive_bayes_misclassified_csv": str(OUTPUT_DIR / "naive_bayes_misclassified_messages.csv"),
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUTPUT_DIR / "evaluation_results.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if verbose:
        print("=" * 72)
        print("NAIVE BAYES - EVALUATION METRICS (HELD-OUT TEST ONLY)")
        print("=" * 72)
        pct_values = naive_bayes_evaluation["metrics_pct"]
        print(f"Test messages scored   : {naive_bayes_evaluation['total_predictions']} (unlabelled data: 0)")
        print(f"Accuracy               : {pct_values['accuracy']:.2f}%")
        print(f"Precision              : {pct_values['precision']:.2f}%")
        print(f"Recall                 : {pct_values['recall']:.2f}%")
        print(f"F1-score               : {pct_values['f1']:.2f}%")
        print(f"Errors                 : {naive_bayes_evaluation['errors']} ({pct_values['error_rate']:.2f}% error rate)")
        print(
            "Confusion matrix       : "
            f"TP={nb_tp}, TN={nb_tn}, FP={nb_fp}, FN={nb_fn}"
        )
        print(f"Incorrect test records : {len(nb_misclassified_rows)}")
        for wrong in nb_misclassified_rows:
            row_no = wrong["test_row"]
            error_type = wrong["error_type"]
            actual_label = wrong["actual_label"]
            predicted_label = wrong["predicted_label"]
            confidence = wrong["confidence_pct"]
            message_excerpt = wrong["message"][:90]
            print(
                f"  row {row_no:>2} [{error_type}] actual={actual_label}, "
                f"predicted={predicted_label}, confidence={confidence:.2f}% | {message_excerpt}"
            )
        print()

        print("=" * 72)
        print("UNLABELLED 50 - PREDICTION ONLY (NO GROUND-TRUTH LABELS)")
        print("=" * 72)
        spam_counts = {
            key: int((unlabeled_predictions[f"{key}_label"] == SPAM).sum())
            for key in MODEL_ORDER
        }
        print(f"Naive Bayes spam predictions        : {spam_counts['naive_bayes']} / 50")
        print(f"Logistic Regression spam predictions: {spam_counts['logistic_regression']} / 50")
        print(f"Linear SVM spam predictions         : {spam_counts['linear_svm']} / 50")
        print(
            "Unanimous model agreement           : "
            f"{int((unlabeled_predictions['agreement'] == 'unanimous').sum())} / 50"
        )
        print("\nSaved artefacts:")
        print(f"  models                  -> {MODEL_DIR}")
        print(f"  model comparison CSV    -> {OUTPUT_DIR / 'model_comparison.csv'}")
        print(f"  unlabelled predictions  -> {OUTPUT_DIR / 'unlabeled_predictions.csv'}")
        print(f"  evaluation JSON         -> {OUTPUT_DIR / 'evaluation_results.json'}")
        print(f"  Naive Bayes evaluation  -> {OUTPUT_DIR / 'naive_bayes_evaluation.json'}")
        print(f"  NB confusion matrix CSV -> {OUTPUT_DIR / 'naive_bayes_confusion_matrix.csv'}")
        print(f"  NB test predictions CSV -> {OUTPUT_DIR / 'naive_bayes_test_predictions.csv'}")
        print(f"  NB incorrect messages   -> {OUTPUT_DIR / 'naive_bayes_misclassified_messages.csv'}")
        print(
            "  TF-IDF vocabulary CSV   -> "
            f"{OUTPUT_DIR / 'tfidf_vocabulary.csv'} "
            f"({tfidf_vocabulary.get('vocabulary_size', 0)} terms)"
        )
        if len(supplementary_test):
            print(f"  Supplementary test CSV  -> {SUPPLEMENTARY_TEST_CSV}")
        print("\nEverything completed successfully.")

    return metadata


if __name__ == "__main__":
    run_evaluation()
