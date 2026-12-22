"""Turn a trained model's prediction into a classroom-friendly trace.

This module does not invent illustrative numbers.  It reads the actual
vocabulary, coefficients, likelihoods, bias and probability output from the
fitted scikit-learn Pipeline.

Every explanation now includes a six-step ``workflow`` list.  The web page
renders those steps in full so students can follow the same calculation a
Python script would print in the terminal.

The returned dictionary is deliberately JSON-friendly so the Flask API can
send it straight to the browser.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from config import NOT_SPAM, SPAM


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _num(value: float) -> str:
    """Compact display for counts/denominators: 10, 9.5, 651.5."""
    value = float(value)
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _get_weight_training_diagnostics(classifier, vectorizer):
    """Cache the actual training matrix/scores used to learn linear weights.

    Logistic Regression weights are checked against the fitted objective's
    gradient using the real 80 train + validation messages. Linear SVM training
    facts (document counts) use the same rows. Returns None if the saved split
    does not match the classifier's fitted train_size.
    """
    cache = getattr(classifier, "_weight_training_diagnostics", None)
    if cache is not None:
        return cache or None
    try:
        from data_loader import load_datasets, split_labeled_data

        labeled, _unlabeled = load_datasets()
        split = split_labeled_data(labeled)
        train_texts = split.train_texts + split.validation_texts
        train_labels = split.train_labels + split.validation_labels
        train_size = int(getattr(classifier, "train_size", 0) or 0)
        if not train_texts or (train_size and len(train_texts) != train_size):
            classifier._weight_training_diagnostics = False
            return None

        matrix = vectorizer.transform(train_texts)
        labels_spam = np.array(
            [1.0 if str(label) == SPAM else 0.0 for label in train_labels],
            dtype=float,
        )
        weights, _bias = classifier.get_linear_components()
        weights = np.asarray(weights, dtype=float)
        hyperparameters = classifier.get_hyperparameters()
        c_value = float(hyperparameters.get("C", 1.0) or 1.0)
        diagnostics = {
            "n_docs": len(train_texts),
            "X": matrix,
            "labels_spam": labels_spam,
            "weights": weights,
            "c_value": c_value,
        }
        if classifier.kind == "logistic_regression":
            pipeline_classes = [str(label) for label in classifier.pipeline.classes_]
            probabilities = classifier.pipeline.predict_proba(train_texts)
            p_spam = probabilities[:, pipeline_classes.index(SPAM)]
            diagnostics["p_spam"] = p_spam
            diagnostics["gradient"] = weights + c_value * np.asarray(
                matrix.T.dot(p_spam - labels_spam)
            ).ravel()
        classifier._weight_training_diagnostics = diagnostics
        return diagnostics
    except Exception:
        try:
            classifier._weight_training_diagnostics = False
        except Exception:
            pass
        return None


def _build_weight_training_info_by_token(classifier, vectorizer, tokens: list[str]) -> dict[str, dict]:
    """Per-token training evidence for how each linear weight was learned."""
    diagnostics = _get_weight_training_diagnostics(classifier, vectorizer)
    if not diagnostics:
        return {}
    vocabulary = vectorizer.vocabulary_
    matrix = diagnostics["X"]
    labels_spam = diagnostics["labels_spam"]
    weights = diagnostics["weights"]
    c_value = float(diagnostics["c_value"])
    is_logistic = classifier.kind == "logistic_regression"
    p_spam = diagnostics.get("p_spam")
    gradient = diagnostics.get("gradient")
    result: dict[str, dict] = {}
    for token in tokens:
        index = vocabulary.get(token)
        if index is None:
            continue
        column = np.asarray(matrix[:, int(index)].todense()).ravel()
        hits = []
        for row_index in np.flatnonzero(column):
            y = float(labels_spam[int(row_index)])
            x_value = float(column[int(row_index)])
            hit = {
                "x": x_value,
                "y": y,
                "actual_spam": y == 1.0,
            }
            if is_logistic and p_spam is not None:
                probability = float(p_spam[int(row_index)])
                hit["p_spam"] = probability
                hit["gradient_term"] = c_value * (probability - y) * x_value
            hits.append(hit)
        info = {
            "n_docs": int(diagnostics["n_docs"]),
            "c_value": c_value,
            "docs_with_term": len(hits),
            "spam_docs_with_term": int(sum(1 for hit in hits if hit["actual_spam"])),
            "not_spam_docs_with_term": int(sum(1 for hit in hits if not hit["actual_spam"])),
            "hits": hits,
            "weight": float(weights[int(index)]),
        }
        if is_logistic and p_spam is not None and gradient is not None:
            info["sum_gradient_terms"] = float(
                sum(hit["gradient_term"] for hit in hits)
            )
            info["gradient_at_fit"] = float(gradient[int(index)])
        result[token] = info
    return result


def _weight_check_lines(
    token: str,
    row: dict,
    info: dict | None,
    *,
    is_svm: bool,
    indent: str = "    ",
) -> list[str]:
    """Explain how a feature's fitted weight w_j is learned from training data."""
    if not info:
        return []
    w_value = float(row.get("weight", info.get("weight", 0.0)))
    c_value = float(info.get("c_value", 1.0))
    docs = int(info.get("docs_with_term", 0))
    spam_docs = int(info.get("spam_docs_with_term", 0))
    ham_docs = int(info.get("not_spam_docs_with_term", 0))
    n_docs = int(info.get("n_docs", 0))
    if is_svm:
        return [
            f"{indent}weight w calculation for {token!r} (learned from training, not from this message):",
            f"{indent}  DF({token}) = {docs} training docs ({spam_docs} spam, {ham_docs} not spam) among {n_docs} training messages",
            f"{indent}  fitted LinearSVC coefficient w_j = {w_value:+.8f} (learned jointly for all 187 features; no per-message closed form)",
        ]
    if "sum_gradient_terms" not in info:
        return []
    lines = [
        f"{indent}weight w calculation for {token!r} (learned from training, not from this message):",
        f"{indent}  gradient check: dJ/dw_j = w_j + C*sum_i (p_i - y_i)*x_ij, C = {c_value:.2f}",
        f"{indent}  DF({token}) = {docs} training docs ({spam_docs} spam, {ham_docs} not spam)",
    ]
    hits = info.get("hits", [])
    max_show = 3
    for index, hit in enumerate(hits[:max_show], start=1):
        y_value = int(hit.get("y", 1.0 if hit.get("actual_spam") else 0.0))
        lines.append(
            f"{indent}    training doc {index}: x_ij = {hit['x']:.8f}, p_i = {hit['p_spam']:.8f}, y_i = {y_value} "
            f"-> C*(p_i-y_i)*x_ij = {hit['gradient_term']:+.8f}"
        )
    if len(hits) > max_show:
        lines.append(
            f"{indent}    ... plus {len(hits) - max_show} more training doc(s); other docs have x_ij = 0"
        )
    sum_terms = float(info.get("sum_gradient_terms", 0.0))
    lines.append(
        f"{indent}  C*sum_i (p_i - y_i)*x_ij = {sum_terms:+.8f}"
    )
    lines.append(
        f"{indent}  w_j + C*sum = {w_value:+.8f} + ({sum_terms:+.8f}) = {w_value + sum_terms:+.8f}  "
        f"(near 0 at L-BFGS optimum) -> fitted w_j = {w_value:+.8f}"
    )
    return lines


def _document_frequency_from_idf(idf_value: float | None, training_docs: int) -> int | None:
    """Recover a term's training document frequency from its fitted IDF.

    TfidfVectorizer(smooth_idf=True) computes
        IDF(t) = ln((1 + N) / (1 + DF(t))) + 1
    so with the fitted IDF value and N (the number of training documents used
    by the pipeline), DF(t) = (1 + N) / exp(IDF(t) - 1) - 1.
    The fitted idf_ array is the source of truth; this inverse gives the exact
    training document count for the display derivation.
    """
    if idf_value is None or training_docs <= 0:
        return None
    try:
        estimate = (1.0 + training_docs) / math.exp(float(idf_value) - 1.0) - 1.0
    except (OverflowError, ZeroDivisionError):
        return None
    rounded = int(round(estimate))
    if rounded < 0 or rounded > training_docs or abs(estimate - rounded) > 1e-3:
        return None
    return rounded


def _softmax_two(score_a: float, score_b: float) -> tuple[float, float]:
    """Stable two-class softmax; avoids exp overflow for large log scores."""
    maximum = max(score_a, score_b)
    exp_a = math.exp(score_a - maximum)
    exp_b = math.exp(score_b - maximum)
    total = exp_a + exp_b
    return exp_a / total, exp_b / total


def _vectorize(classifier, text: str):
    """Return pipeline, vectorizer, analyzer tokens, unknown words and matrix."""
    pipeline = classifier.pipeline
    if pipeline is None:
        raise RuntimeError("Train or load the model before explaining a prediction.")

    vectorizer = pipeline.named_steps["vectorizer"]
    classifier_step = pipeline.named_steps["classifier"]
    analyzer = vectorizer.build_analyzer()
    tokens = [str(token) for token in analyzer(text)]
    vocabulary = vectorizer.vocabulary_
    unknown_tokens = [token for token in dict.fromkeys(tokens) if token not in vocabulary]
    matrix = vectorizer.transform([text])
    feature_names = [str(name) for name in vectorizer.get_feature_names_out()]
    dense = matrix.toarray()[0]
    return pipeline, vectorizer, classifier_step, tokens, unknown_tokens, feature_names, dense


def _known_in_message(tokens: list[str], vocabulary: dict) -> list[str]:
    """Unique known tokens, preserving the order they appear in the message."""
    known: list[str] = []
    seen = set()
    for token in tokens:
        if token in vocabulary and token not in seen:
            seen.add(token)
            known.append(token)
    return known


def _top_terms(rows: list[dict], field: str, positive: bool, limit: int = 5) -> list[dict]:
    if positive:
        candidates = [row for row in rows if row.get(field, 0.0) > 0]
        candidates.sort(key=lambda row: row[field], reverse=True)
    else:
        candidates = [row for row in rows if row.get(field, 0.0) < 0]
        candidates.sort(key=lambda row: row[field])
    return [
        {"token": row["token"], "value": _round(row[field])}
        for row in candidates[:limit]
    ]


def _step(number: int, title: str, body: str) -> dict[str, Any]:
    return {"step": number, "title": title, "body": body}


def _format_removed_tokens(items: list[str]) -> str:
    """Group removed items in first-seen order for the cleaning trace."""
    if not items:
        return "none"
    counts: dict[str, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return ", ".join(f"{item!r} x{count}" for item, count in counts.items())


def _cleaning_step_text(text: str, tokens: list[str], *, tfidf: bool) -> str:
    """Show exactly how the fitted vectorizer cleaned this message.

    The vectorizers lowercase text, treat punctuation as separators, and keep
    word tokens of two or more characters.  Repeats are deliberately retained
    (no deduplication) and no stopword list is applied.
    """
    lowered = text.lower()
    removed_punctuation = re.findall(r"[^\w\s]", lowered, flags=re.UNICODE)
    raw_words = re.findall(r"\w+", lowered, flags=re.UNICODE)
    removed_short = [word for word in raw_words if len(word) < 2]

    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    repeated = {token: count for token, count in counts.items() if count > 1}
    if repeated:
        repeated_text = ", ".join(
            f"{token!r} x{count}" for token, count in repeated.items()
        )
        if tfidf:
            repeated_text += (
                " — kept, not deduplicated; TF uses every occurrence "
                "(raw TF-IDF = count * IDF before L2 normalisation)"
            )
        else:
            repeated_text += (
                " — kept, not deduplicated; Naive Bayes uses every occurrence "
                "as count(w) in the score"
            )
    else:
        repeated_text = "none — every token appears once"

    lines = [
        f"Original text               : {text}",
        f"Lowercased                  : {lowered}",
        f"Punctuation/symbols removed : {_format_removed_tokens(removed_punctuation)}",
        "                              (punctuation is a separator; only word tokens are kept)",
        f"Single-letter tokens dropped: {_format_removed_tokens(removed_short)}",
        "                              (rule: token must contain 2+ word characters; 'a' is dropped, 'an' is kept)",
        f"Final tokens ({len(tokens)})          : {tokens!r}",
        f"Repeated tokens             : {repeated_text}",
        "Stopword removal            : none (stop_words=None; negation words such as 'not'/'no' are preserved)",
        "Unknown/OOV tokens          : listed in Step 3; tokens outside the fitted vocabulary do not add score",
    ]
    return "\n".join(lines)


def _base_result(classifier, text: str, tokens: list[str], unknown: list[str], prediction: dict) -> dict[str, Any]:
    return {
        "message": text,
        "model": classifier.kind,
        "display_name": classifier.display_name,
        "feature_type": classifier.feature_type,
        "description": classifier.summary,
        "hyperparameters": classifier.get_hyperparameters(),
        "tokens": tokens,
        "unknown_tokens": unknown,
        "label": prediction["label"],
        "confidence": prediction["confidence"],
        "probabilities": prediction["probabilities"],
    }


# ============================================================================
# Naive Bayes — the six-step report
# ============================================================================


def _nb_term_line(
    word: str,
    class_label: str,
    message_count: int,
    train_count: int,
    class_words: float,
    vocab_size: int,
    alpha: float,
    log_prob: float,
) -> str:
    """Build one substituted NB log-likelihood term using real counts."""
    numerator = train_count + alpha
    smoothing_part = alpha * vocab_size
    denominator = class_words + smoothing_part
    probability = math.exp(log_prob)
    multiplier = f"{message_count} * " if message_count != 1 else ""
    line = (
        f"  + {multiplier}log P({word} | {class_label}) = "
        f"{multiplier}log((count {train_count} + smooth {_num(alpha)}) / "
        f"(class_words {_num(class_words)} + (smooth {_num(alpha)} * vocab {vocab_size}))) "
        f"= {multiplier}log({_num(numerator)} / ({_num(class_words)} + {_num(smoothing_part)})) "
        f"= {multiplier}log({_num(numerator)}/{_num(denominator)}) "
        f"= {multiplier}log({probability:.8f})"
    )
    if message_count != 1:
        line += f" = {message_count} * ({log_prob:.4f})"
    line += f" = {message_count * log_prob:.4f}"
    return line


def _nb_workflow(
    *,
    text: str,
    tokens: list[str],
    known_tokens: list[str],
    unknown_tokens: list[str],
    rows_by_token: dict[str, dict],
    spam_docs: int,
    ham_docs: int,
    spam_words: float,
    ham_words: float,
    vocab_size: int,
    alpha: float,
    prior_spam: float,
    prior_ham: float,
    spam_log_prior: float,
    ham_log_prior: float,
    score_spam: float,
    score_ham: float,
    spam_probability: float,
    ham_probability: float,
    label: str,
) -> list[dict[str, Any]]:
    """Create the exact six-section report for one NB prediction."""
    total_docs = spam_docs + ham_docs

    # STEP 1 -----------------------------------------------------------------
    step1 = _cleaning_step_text(text, tokens, tfidf=False)

    # STEP 2 -----------------------------------------------------------------
    step2 = (
        f"Total training messages: {total_docs}\n"
        f"P(spam) = {spam_docs}/{total_docs} = {prior_spam:.4f}\n"
        f"P(not spam) = {ham_docs}/{total_docs} = {prior_ham:.4f}\n"
        f"Vocabulary size: {vocab_size}"
    )

    # STEP 3 -----------------------------------------------------------------
    step3 = (
        f"Known words  : {known_tokens!r}\n"
        f"Unknown words: {unknown_tokens!r}"
    )

    # STEP 4 -----------------------------------------------------------------
    word_width = max([4, len("word")] + [len(token) for token in known_tokens])
    table_lines = [
        f"Formula: P(word|class) = (count + alpha) / (class_words + (alpha * vocabulary_size))",
        f"alpha = {_num(alpha)}, vocabulary_size = {vocab_size}",
        "",
        f"{'word':<{word_width}}  {'count(spam)':>12}  {'P(w|spam)':>14}  {'count(not spam)':>15}  {'P(w|not spam)':>16}",
    ]
    if known_tokens:
        for token in known_tokens:
            row = rows_by_token[token]
            table_lines.append(
                f"{token:<{word_width}}  {row['training_count_spam']:>12d}  "
                f"{row['p_spam']:>14.5f}  {row['training_count_not_spam']:>15d}  "
                f"{row['p_not_spam']:>16.5f}"
            )
    else:
        table_lines.append("  (no known words in this message)")
    table_lines.extend(
        [
            "",
            "count(spam) / count(not spam) are occurrences of fitted-vocabulary words in the training corpus.",
            "Use the current-message occurrence count in Step 5 if a word repeats.",
        ]
    )

    # Worked arithmetic for every known word so the Laplace formula is not
    # just a table of final numbers.  Class word totals and vocabulary size
    # come from the fitted MultinomialNB pipeline.
    smoothing_part = alpha * vocab_size
    spam_denominator = spam_words + smoothing_part
    ham_denominator = ham_words + smoothing_part
    table_lines.append("")
    if known_tokens:
        table_lines.extend(
            [
                "Step-by-step substitution for each known word:",
                f"  Smoothing term: alpha * vocabulary_size = {_num(alpha)} * {vocab_size} = {_num(smoothing_part)}",
                f"  spam denominator: class_words + smoothing = {_num(spam_words)} + {_num(smoothing_part)} = {_num(spam_denominator)}",
                f"  not spam denominator: class_words + smoothing = {_num(ham_words)} + {_num(smoothing_part)} = {_num(ham_denominator)}",
            ]
        )
        for token in known_tokens:
            row = rows_by_token[token]
            spam_numerator = row["training_count_spam"] + alpha
            ham_numerator = row["training_count_not_spam"] + alpha
            table_lines.extend(
                [
                    "",
                    f"  {token}:",
                    (
                        f"    P({token} | spam) = "
                        f"({row['training_count_spam']} + {_num(alpha)}) / "
                        f"({_num(spam_words)} + ({_num(alpha)} * {vocab_size})) = "
                        f"{_num(spam_numerator)} / ({_num(spam_words)} + {_num(smoothing_part)}) = "
                        f"{_num(spam_numerator)} / {_num(spam_denominator)} = "
                        f"{row['p_spam']:.5f}"
                    ),
                    (
                        f"    P({token} | not spam) = "
                        f"({row['training_count_not_spam']} + {_num(alpha)}) / "
                        f"({_num(ham_words)} + ({_num(alpha)} * {vocab_size})) = "
                        f"{_num(ham_numerator)} / ({_num(ham_words)} + {_num(smoothing_part)}) = "
                        f"{_num(ham_numerator)} / {_num(ham_denominator)} = "
                        f"{row['p_not_spam']:.5f}"
                    ),
                ]
            )
    else:
        table_lines.append("No known words to substitute in this message.")
    step4 = "\n".join(table_lines)

    # STEP 5 -----------------------------------------------------------------
    step5_lines = [
        "Formula: score(class) = log P(class) + sum count_message(w) * log P(word | class)",
        "",
        "Detailed explanation:",
        "  P(class)      = class messages / total messages (prior probability)",
        f"  P(word|class) = (count + alpha) / (class_words + alpha * vocab); alpha = {_num(alpha)}",
        "    count       = how many times this word appears in that class",
        "    alpha       = Laplace smoothing (so a word never has probability 0)",
        "    class_words = total fitted-vocabulary word occurrences in that class's training messages",
        f"    vocab       = {vocab_size} vocabulary words retained from the training data",
        "  message count = how many times this word appears in the current message",
        "  log           = logarithm; turns multiplication into addition",
        "  sum           = add count_message(w) * log P(w | class) for every known word",
        "  Winner        = class with the HIGHER total log score (see Step 6)",
        "",
        "Numbers for this training data:",
        f"  total messages = {total_docs}",
        f"  spam: class_docs = {spam_docs}, class_words = {_num(spam_words)}",
        f"  not spam: class_docs = {ham_docs}, class_words = {_num(ham_words)}",
        f"  vocab = {vocab_size}",
        "",
        "For spam:",
        f"  log P(spam) = log({spam_docs}/{total_docs}) = log({prior_spam:.4f}) = {spam_log_prior:.4f}",
    ]

    spam_terms: list[float] = []
    ham_terms: list[float] = []
    for token in known_tokens:
        row = rows_by_token[token]
        message_count = row["count"]
        spam_term = message_count * row["log_spam"]
        ham_term = message_count * row["log_not_spam"]
        spam_terms.append(spam_term)
        ham_terms.append(ham_term)
        step5_lines.append(
            _nb_term_line(
                token,
                "spam",
                message_count,
                row["training_count_spam"],
                spam_words,
                vocab_size,
                alpha,
                row["log_spam"],
            )
        )
    if not known_tokens:
        step5_lines.append("  (no known words in this message; only the prior contributes)")
    spam_sum_parts = [f"({spam_log_prior:.4f})"] + [f"({term:.4f})" for term in spam_terms]
    step5_lines.append(f"  Total log score = {' + '.join(spam_sum_parts)} = {score_spam:.4f}")

    step5_lines.extend(
        [
            "",
            "For not spam:",
            f"  log P(not spam) = log({ham_docs}/{total_docs}) = log({prior_ham:.4f}) = {ham_log_prior:.4f}",
        ]
    )
    for token in known_tokens:
        row = rows_by_token[token]
        message_count = row["count"]
        step5_lines.append(
            _nb_term_line(
                token,
                "not spam",
                message_count,
                row["training_count_not_spam"],
                ham_words,
                vocab_size,
                alpha,
                row["log_not_spam"],
            )
        )
    if not known_tokens:
        step5_lines.append("  (no known words in this message; only the prior contributes)")
    ham_sum_parts = [f"({ham_log_prior:.4f})"] + [f"({term:.4f})" for term in ham_terms]
    step5_lines.append(f"  Total log score = {' + '.join(ham_sum_parts)} = {score_ham:.4f}")
    step5_lines.extend(
        [
            "",
            "Rounded display note: log values above are rounded for readability; the model's final",
            "probabilities use full-precision scores. Tiny last-decimal differences are rounding only.",
        ]
    )
    step5 = "\n".join(step5_lines)

    # STEP 6 -----------------------------------------------------------------
    score_gap = score_spam - score_ham
    if abs(score_gap) < 1e-12:
        compare_line = f"scores are tied at {score_spam:.4f}; scikit-learn's tie order selected {label}"
    elif score_gap > 0:
        compare_line = f"{score_spam:.4f} (spam) > {score_ham:.4f} (not spam)"
    else:
        compare_line = f"{score_ham:.4f} (not spam) > {score_spam:.4f} (spam)"
    # Two-class softmax/normalisation of the log scores.  Subtract the maximum
    # score first so exp() never underflows/overflows even for long messages.
    max_score = max(score_spam, score_ham)
    diff_spam = score_spam - max_score
    diff_ham = score_ham - max_score
    exp_spam = math.exp(diff_spam)
    exp_ham = math.exp(diff_ham)
    denominator = exp_spam + exp_ham

    step6_lines = [
        "Rule: select the class with the HIGHER log score.",
        f"Log score(spam) = {score_spam:.4f}",
        f"Log score(not spam) = {score_ham:.4f}",
        f"Compare: {compare_line}",
        f"Selected class: {label}",
        "",
        "How the probabilities are calculated from the log scores (two-class softmax):",
        "  P(class | message) = exp(score(class) - M) / sum_over_classes exp(score(class) - M)",
        f"  score(spam) = {score_spam:.6f}",
        f"  score(not spam) = {score_ham:.6f}",
        f"  M = max(score_spam, score_not_spam) = {max_score:.6f}  (subtract M for numerical stability)",
        f"  exp(score(spam) - M)     = exp({diff_spam:.6f}) = {exp_spam:.6f}",
        f"  exp(score(not spam) - M) = exp({diff_ham:.6f}) = {exp_ham:.6f}",
        f"  denominator = {exp_spam:.6f} + {exp_ham:.6f} = {denominator:.6f}",
        f"  P(spam | message)     = {exp_spam:.6f} / {denominator:.6f} = {spam_probability:.4f} ({spam_probability * 100:.2f}%)",
        f"  P(not spam | message) = {exp_ham:.6f} / {denominator:.6f} = {ham_probability:.4f} ({ham_probability * 100:.2f}%)",
        "",
        f"Prediction: {label}",
    ]
    step6 = "\n".join(step6_lines)

    return [
        _step(1, "CLEAN, NORMALIZE AND TOKENIZE", step1),
        _step(2, "CLASS PRIORS FROM TRAINING DATA", step2),
        _step(3, "KEEP WORDS THE MODEL KNOWS", step3),
        _step(4, "WORD PROBABILITIES WITH LAPLACE SMOOTHING", step4),
        _step(5, "APPLY NAIVE BAYES FORMULA", step5),
        _step(6, "FINAL PREDICTION", step6),
    ]


def explain_naive_bayes(classifier, text: str) -> dict[str, Any]:
    """Explain a Multinomial Naive Bayes prediction with real likelihoods."""
    prediction = classifier.predict_one(text)
    pipeline, vectorizer, nb, tokens, unknown, feature_names, dense = _vectorize(classifier, text)

    classes = [str(label) for label in pipeline.classes_]
    spam_index = classes.index(SPAM)
    ham_index = classes.index(NOT_SPAM)
    spam_log_prior = float(nb.class_log_prior_[spam_index])
    ham_log_prior = float(nb.class_log_prior_[ham_index])
    spam_log_prob = nb.feature_log_prob_[spam_index]
    ham_log_prob = nb.feature_log_prob_[ham_index]
    spam_training_counts = nb.feature_count_[spam_index]
    ham_training_counts = nb.feature_count_[ham_index]

    spam_docs = int(round(float(nb.class_count_[spam_index])))
    ham_docs = int(round(float(nb.class_count_[ham_index])))
    total_docs = spam_docs + ham_docs
    prior_spam = spam_docs / total_docs if total_docs else 0.0
    prior_ham = ham_docs / total_docs if total_docs else 0.0

    total_spam_words = float(np.sum(spam_training_counts))
    total_ham_words = float(np.sum(ham_training_counts))
    vocab_size = len(feature_names)
    alpha = float(nb.alpha)

    rows: list[dict] = []
    score_spam = spam_log_prior
    score_ham = ham_log_prior
    for index in np.flatnonzero(dense):
        token = feature_names[int(index)]
        message_count = int(round(float(dense[index])))
        p_spam = float(np.exp(spam_log_prob[index]))
        p_ham = float(np.exp(ham_log_prob[index]))
        spam_term = message_count * float(spam_log_prob[index])
        ham_term = message_count * float(ham_log_prob[index])
        difference = spam_term - ham_term
        score_spam += spam_term
        score_ham += ham_term
        rows.append(
            {
                "token": token,
                "count": message_count,
                "training_count_spam": int(round(float(spam_training_counts[index]))),
                "training_count_not_spam": int(round(float(ham_training_counts[index]))),
                "p_spam": _round(p_spam, 8),
                "p_not_spam": _round(p_ham, 8),
                "log_spam": _round(float(spam_log_prob[index]), 8),
                "log_not_spam": _round(float(ham_log_prob[index]), 8),
                "log_likelihood_ratio": _round(float(spam_log_prob[index] - ham_log_prob[index])),
                "spam_term": _round(spam_term),
                "not_spam_term": _round(ham_term),
                "difference": _round(difference),
            }
        )

    rows.sort(key=lambda row: abs(row["difference"]), reverse=True)
    rows_by_token = {row["token"]: row for row in rows}
    computed_p_spam, computed_p_ham = _softmax_two(score_spam, score_ham)
    spam_probability = computed_p_spam
    ham_probability = computed_p_ham
    top_spam = _top_terms(rows, "difference", positive=True)
    top_not_spam = _top_terms(rows, "difference", positive=False)

    known_tokens = [
        token for token in _known_in_message(tokens, vectorizer.vocabulary_)
        if token in rows_by_token
    ]
    workflow = _nb_workflow(
        text=text,
        tokens=tokens,
        known_tokens=known_tokens,
        unknown_tokens=unknown,
        rows_by_token=rows_by_token,
        spam_docs=spam_docs,
        ham_docs=ham_docs,
        spam_words=total_spam_words,
        ham_words=total_ham_words,
        vocab_size=vocab_size,
        alpha=alpha,
        prior_spam=prior_spam,
        prior_ham=prior_ham,
        spam_log_prior=spam_log_prior,
        ham_log_prior=ham_log_prior,
        score_spam=score_spam,
        score_ham=score_ham,
        spam_probability=spam_probability,
        ham_probability=ham_probability,
        label=prediction["label"],
    )
    workflow_text = "\n\n".join(
        f"STEP {step['step']}: {step['title']}\n{step['body']}" for step in workflow
    )

    result = _base_result(classifier, text, tokens, unknown, prediction)
    result.update(
        {
            "algorithm": {
                "feature_type": "Bag of Words",
                "classifier": "MultinomialNB",
                "alpha": alpha,
                "vocabulary_size": vocab_size,
            },
            "scores": {
                "spam_log_score": _round(score_spam),
                "not_spam_log_score": _round(score_ham),
                "spam_prior_log": _round(spam_log_prior),
                "not_spam_prior_log": _round(ham_log_prior),
            },
            "total_word_counts": {
                "spam": int(total_spam_words),
                "not_spam": int(total_ham_words),
            },
            "training_class_docs": {"spam": spam_docs, "not_spam": ham_docs},
            "prior_probabilities": {"spam": _round(prior_spam), "not_spam": _round(prior_ham)},
            "feature_rows": rows,
            "top_spam": top_spam,
            "top_not_spam": top_not_spam,
            "formula": "score(c) = log P(c) + Σ count(w) × log P(w | c)",
            "workflow": workflow,
            "workflow_text": workflow_text,
            "calculation": workflow_text,
            "notes": [
                "Naive Bayes treats words as conditionally independent. That assumption is not literally true, but it still gives a useful ranking.",
                "Laplace smoothing prevents a single unseen training word from forcing a zero probability.",
                "The shown posterior is the actual normalised model output for this message.",
                "Displayed terms are rounded to 4 decimals; the model's final probabilities use full-precision scores.",
            ],
        }
    )
    return result


# ============================================================================
# Logistic Regression and Linear SVM — six-step reports on TF-IDF
# ============================================================================


def _svm_calibration_parameters(classifier) -> tuple[float, float] | None:
    """Read fitted sigmoid-calibration parameters (a, b) if available.

    With CalibratedClassifierCV(method='sigmoid') on a binary SVM, the fitted
    calibrator maps f(x) to spam probability with
        P(spam) = 1 / (1 + exp(a * f(x) + b)).
    The formula is verified against pipeline.predict_proba in tests.
    """
    try:
        calibrated = classifier.pipeline.named_steps["classifier"]
        classes = [str(label) for label in classifier.pipeline.classes_]
        if len(classes) != 2 or classes[1] != SPAM:
            return None
        calibrated_models = getattr(calibrated, "calibrated_classifiers_", [])
        if not calibrated_models:
            return None
        calibrators = getattr(calibrated_models[0], "calibrators", [])
        if not calibrators:
            return None
        calibrator = calibrators[0]
        if not hasattr(calibrator, "a_") or not hasattr(calibrator, "b_"):
            return None
        return float(calibrator.a_), float(calibrator.b_)
    except Exception:
        return None


def _linear_workflow(
    *,
    classifier,
    text: str,
    tokens: list[str],
    known_tokens: list[str],
    unknown_tokens: list[str],
    rows_by_token: dict[str, dict],
    feature_names: list[str],
    bias: float,
    raw_score: float,
    probability_spam: float,
    probability_ham: float,
    prediction: dict,
    weight_norm: float | None,
    margin: float | None,
    hinge: float | None,
    doc_tfidf_norm: float = 1.0,
    calibration_params: tuple[float, float] | None = None,
    raw_tfidf_precise: dict[str, float] | None = None,
    weight_training_by_token: dict[str, dict] | None = None,
) -> list[dict[str, Any]]:
    """Six-section workflow for a fitted linear TF-IDF classifier."""
    training_docs = int(getattr(classifier, "train_size", 0) or 0)
    word_width = max([4, len("word")] + [len(token) for token in known_tokens])
    is_svm = classifier.kind == "linear_svm"
    weight_info_map = weight_training_by_token or {}
    default_c = classifier.get_hyperparameters().get("C", 1.0)

    # STEP 1 -----------------------------------------------------------------
    step1 = _cleaning_step_text(text, tokens, tfidf=True)

    # STEP 2 -----------------------------------------------------------------
    docs_line = (
        f"Training messages used by fitted pipeline: {training_docs}"
        if training_docs
        else "Training messages used by fitted pipeline: stored in model metadata"
    )
    step2 = (
        f"{docs_line}\n"
        f"TF-IDF vocabulary size: {len(feature_names)}\n"
        "Token rule: lowercase + Unicode word tokens (2+ characters)\n"
        f"IDF(t) = ln((1 + N) / (1 + DF(t))) + 1, with N = {training_docs if training_docs else 'training messages'} and smooth_idf=True (ln = natural log)\n"
        "raw TF-IDF(t) = TF(t) * IDF(t); each message vector is L2-normalised"
    )

    # STEP 3 -----------------------------------------------------------------
    step3 = (
        f"Known words  : {known_tokens!r}\n"
        f"Unknown words: {unknown_tokens!r}"
    )

    # STEP 4 -----------------------------------------------------------------
    step4_lines = [
        f"Learned bias b = {bias:.8f}",
        "",
        f"{'word':<{word_width}}  {'TF-IDF x':>12}  {'weight w':>14}  {'push (w*x)':>16}",
    ]
    if known_tokens:
        for token in known_tokens:
            row = rows_by_token[token]
            step4_lines.append(
                f"{token:<{word_width}}  {row['tfidf']:>12.6f}  "
                f"{row['weight']:>14.6f}  {row['contribution']:>16.6f}"
            )
    else:
        step4_lines.append("  (no known features in this message; only the bias contributes)")
    if is_svm and weight_norm is not None:
        step4_lines.extend(["", f"||w|| = {weight_norm:.8f}"])
    step4_lines.extend(["", "Only active features (non-zero TF-IDF values) are listed."])

    if known_tokens:
        first_token = known_tokens[0]
        first_row = rows_by_token[first_token]
        step4_lines.extend(
            [
                "",
                f"How the table row for {first_token!r} is calculated:",
                f"  TF = count of {first_token!r} in this message = {first_row['term_count']}",
                f"  IDF = {first_row['idf']:.8f}  (full derivation below)",
                f"  raw TF-IDF = TF * IDF = {first_row['term_count']} * {first_row['idf']:.8f} = {first_row['raw_tfidf']:.8f}",
                f"  L2 norm = {doc_tfidf_norm:.8f}  (full derivation below)",
                f"  TF-IDF x = raw TF-IDF / L2 norm = {first_row['raw_tfidf']:.8f} / {doc_tfidf_norm:.8f} = {first_row['tfidf']:.8f}  (table shows {first_row['tfidf']:.6f})",
                f"  weight w = fitted coefficient for {first_token!r} = {first_row['weight']:+.8f}  (table shows {first_row['weight']:.6f}; learned during training — see below)",
                f"  push (w * x) = w * TF-IDF x = ({first_row['weight']:+.8f}) * ({first_row['tfidf']:.8f}) = {first_row['contribution']:+.8f}  (table shows {first_row['contribution']:.6f})",
                "  Repeat the same steps for every row; sum all pushes + bias b = final raw score z/f(x).",
                "",
                "How weights w are learned (training-time parameters, not calculated from this message):",
            ]
        )
        if is_svm:
            step4_lines.extend(
                [
                    f"  Linear SVM objective minimised by liblinear over {training_docs} training messages:",
                    f"    L(w,b) = 0.5*||w||^2 + C*sum_i max(0, 1 - y_i*(w·x_i + b)), C = {default_c}",
                    "    y_i = +1 for spam, -1 for not spam; all 187 weights are learned jointly.",
                    "  The fitted LinearSVC coef_[j] becomes w_j; CalibratedClassifierCV afterwards fits a separate sigmoid mapping.",
                ]
            )
        else:
            step4_lines.extend(
                [
                    f"  Logistic Regression objective minimised by L-BFGS over {training_docs} training messages:",
                    f"    J(w,b) = 0.5*||w||^2 + C*sum_i log(1 + exp(-y_i*(w·x_i + b))), C = {default_c}",
                    "    y_i = 1 for spam, 0 for not spam; p_i = sigmoid(w·x_i + b); all 187 weights are learned jointly.",
                    "    coordinate gradient: dJ/dw_j = w_j + C*sum_i (p_i - y_i)*x_ij",
                ]
            )
        first_weight_info = weight_info_map.get(first_token)
        if first_weight_info:
            step4_lines.extend(
                _weight_check_lines(
                    first_token,
                    first_row,
                    first_weight_info,
                    is_svm=is_svm,
                    indent="  ",
                )
            )

    step4_lines.extend(
        [
            "",
            "Step-by-step TF-IDF and weight calculation for each known feature:",
            f"  L2 norm of the raw TF-IDF vector for this message = {doc_tfidf_norm:.8f}",
        ]
    )
    norm_explanation: list[str] = [
        "  How this L2 norm is calculated:",
        "    Formula: ||raw TF-IDF||_2 = sqrt(sum over all vocabulary features of (raw TF-IDF_j)^2)",
        f"    Vocabulary size = {len(feature_names)}; zero coordinates add 0^2 = 0.",
    ]
    if known_tokens:
        square_lines: list[str] = []
        squared_values: list[float] = []
        for token in known_tokens:
            row = rows_by_token[token]
            raw_value = float(
                (raw_tfidf_precise or {}).get(
                    token,
                    row.get("raw_tfidf") if row.get("raw_tfidf") is not None else 0.0,
                )
            )
            squared = raw_value * raw_value
            squared_values.append(squared)
            square_lines.append(
                f"      {token}: raw TF-IDF = {raw_value:.8f} -> "
                f"({raw_value:.8f})^2 = {squared:.8f}"
            )
        sum_squares = sum(squared_values)
        sqrt_value = math.sqrt(sum_squares)
        norm_explanation.extend(square_lines)
        norm_explanation.extend(
            [
                f"    Sum of squared raw TF-IDF values = {sum_squares:.8f}",
                f"    L2 norm = sqrt({sum_squares:.8f}) = {sqrt_value:.8f}",
            ]
        )
    else:
        norm_explanation.append(
            "    No active features: all raw TF-IDF values are 0, so the norm is sqrt(0) = 0 "
            "(a safe divisor of 1.0 is used because the normalised vector is all zeros)."
        )
    step4_lines.extend(norm_explanation)
    step4_lines.extend(
        [
            "  raw TF-IDF = TF (count in message) * IDF",
            "  TF-IDF x = raw TF-IDF / L2_norm",
            "  push = learned weight w * TF-IDF x",
        ]
    )
    if known_tokens:
        for token in known_tokens:
            row = rows_by_token[token]
            step4_lines.extend(
                [
                    "",
                    f"  {token}:",
                    f"    TF (count in this message) = {row['term_count']}",
                ]
            )
            if row.get("idf") is not None:
                step4_lines.append(f"    IDF = {row['idf']:.8f}")
                doc_freq = row.get("document_frequency")
                if training_docs and doc_freq is not None:
                    numerator = 1 + training_docs
                    denominator = 1 + int(doc_freq)
                    ratio = numerator / denominator
                    log_ratio = math.log(ratio)
                    calculated_idf = log_ratio + 1.0
                    idf_prefix = f"      IDF({token})"
                    idf_align = " " * (len(idf_prefix) + 1)
                    step4_lines.extend(
                        [
                            "    How this IDF is calculated (fitted vectorizer, smooth_idf=True):",
                            "      IDF(t) = ln((1 + N) / (1 + DF(t))) + 1",
                            f"      N = training documents used by fitted vectorizer = {training_docs}",
                            f"      DF({token}) = number of training documents containing {token!r} = {doc_freq}",
                            f"{idf_prefix} = ln((1 + {training_docs}) / (1 + {doc_freq})) + 1",
                            f"{idf_align}= ln({numerator} / {denominator}) + 1",
                            f"{idf_align}= ln({ratio:.8f}) + 1",
                            f"{idf_align}= {log_ratio:.8f} + 1",
                            f"{idf_align}= {calculated_idf:.8f}",
                        ]
                    )
                step4_lines.extend(
                    [
                        f"    raw TF-IDF = TF * IDF = {row['term_count']} * {row['idf']:.8f} = {row['raw_tfidf']:.8f}",
                        f"    L2-normalised TF-IDF x = raw TF-IDF / L2_norm = {row['raw_tfidf']:.8f} / {doc_tfidf_norm:.8f} = {row['tfidf']:.8f}",
                    ]
                )
            else:
                step4_lines.append(f"    TF-IDF x = {row['tfidf']:.8f}")
            step4_lines.extend(
                [
                    f"    learned weight w = {row['weight']:+.8f}",
                    f"    push = w * x = ({row['weight']:+.8f}) * ({row['tfidf']:.8f}) = {row['contribution']:+.8f}",
                ]
            )
            step4_lines.extend(
                _weight_check_lines(
                    token,
                    row,
                    weight_info_map.get(token),
                    is_svm=is_svm,
                    indent="    ",
                )
            )
    else:
        step4_lines.append("  No known features: the TF-IDF vector is all zeros, so only the bias contributes.")
    step4 = "\n".join(step4_lines)

    ordered_pushes = [rows_by_token[token]["contribution"] for token in known_tokens]
    pushes = sum(ordered_pushes)
    push_terms = " + ".join(f"({value:+.8f})" for value in ordered_pushes)
    substitution_line = f"({bias:+.8f})" + (f" + {push_terms}" if push_terms else "")
    if is_svm:
        # STEP 5 -------------------------------------------------------------
        l2_penalty = 0.5 * float(weight_norm or 0.0) ** 2
        norm_value = float(weight_norm or 0.0)
        margin_value = float(margin or 0.0)
        c_value = classifier.get_hyperparameters().get("C", "—")
        predicted_sign_value = 1 if prediction["label"] == SPAM else -1
        hinge_inner = 1.0 - predicted_sign_value * raw_score
        hinge_value = max(0.0, hinge_inner)
        step5_lines = [
            "Formula: f(x) = b + sum(w_i * x_i)  (linear margin score)",
            "         hinge loss = max(0, 1 - y * f(x))",
            f"         L2-regularised SVM objective: 0.5 * ||w||^2 + C * sum(hinge losses), C = {c_value}",
            "         CalibratedClassifierCV(method='sigmoid') maps f(x) to a probability",
            "",
            f"bias b = {bias:.8f}",
            "Substitute each feature push into f(x):",
            f"  f(x) = {substitution_line} = {raw_score:.8f}",
            f"sum of feature pushes = {pushes:.8f}",
            f"raw decision score f(x) = {raw_score:.8f}",
            "",
            f"||w|| = sqrt(sum over all vocabulary weights w_j^2) = {norm_value:.8f}",
            f"L2 penalty term = 0.5 * ||w||^2 = 0.5 * ({norm_value:.8f})^2 = {l2_penalty:.8f}",
            f"geometric margin = |f(x)| / ||w|| = |{raw_score:.8f}| / {norm_value:.8f} = {margin_value:.8f}",
            f"hinge loss if predicted class ({prediction['label']}) is true (y = {predicted_sign_value:+d}):",
            f"  max(0, 1 - y*f(x)) = max(0, 1 - ({predicted_sign_value:+d}) * ({raw_score:.8f})) = max(0, {hinge_inner:.8f}) = {hinge_value:.8f}",
            "",
            "Sigmoid calibration of the raw SVM score:",
        ]
        if calibration_params is not None:
            cal_a, cal_b = calibration_params
            exponent = cal_a * raw_score + cal_b
            try:
                exp_exponent = math.exp(exponent)
            except OverflowError:
                exp_exponent = float("inf")
            calibrated_from_formula = 1.0 / (1.0 + exp_exponent) if math.isfinite(exp_exponent) else 0.0
            step5_lines.extend(
                [
                    "  P(spam | x) = 1 / (1 + exp(a * f(x) + b))",
                    f"  fitted calibrator: a = {cal_a:.8f}, b = {cal_b:.8f}",
                    f"  a * f(x) + b = ({cal_a:.8f}) * ({raw_score:.8f}) + ({cal_b:.8f}) = {exponent:.8f}",
                    f"  P(spam | x) = 1 / (1 + exp({exponent:.8f})) = {calibrated_from_formula:.8f}",
                    f"  P(not spam | x) = 1 - P(spam | x) = {1.0 - calibrated_from_formula:.8f}",
                ]
            )
        else:
            step5_lines.extend(
                [
                    "  The fitted calibrator maps f(x) to a probability with a sigmoid.",
                    f"  calibrated P(spam) = {probability_spam:.6f}",
                    f"  calibrated P(not spam) = {probability_ham:.6f}",
                ]
            )
        step5 = "\n".join(step5_lines)
        # STEP 6 -------------------------------------------------------------
        raw_side = SPAM if raw_score > 0 else NOT_SPAM
        threshold_relation = ">=" if probability_spam >= 0.5 else "<"
        step6 = (
            "Raw linear SVM boundary: f(x) > 0 -> spam side; f(x) <= 0 -> not spam side.\n"
            f"Raw decision score f(x) = {raw_score:.8f}\n"
            "CalibratedClassifierCV turns f(x) into calibrated class probabilities.\n"
            "Final rule: choose the class with the higher calibrated probability "
            "(P(spam) >= 0.5 -> spam).\n"
            f"Compare: Calibrated P(spam) = {probability_spam:.4f} {threshold_relation} 0.5\n"
            f"Calibrated P(spam | message) = {probability_spam:.4f} ({probability_spam * 100:.2f}%)\n"
            f"Calibrated P(not spam | message) = {probability_ham:.4f} ({probability_ham * 100:.2f}%)\n"
            f"Selected class: {prediction['label']}\n"
            f"Confidence for selected class: {prediction['confidence']:.2f}%\n"
            f"Prediction: {prediction['label']}"
        )
        if raw_side != prediction["label"]:
            step6 += (
                f"\nNote: raw f(x) is on the {raw_side} side of 0, but the fitted calibration "
                f"shifts the 0.5 probability threshold; the calibrated label is {prediction['label']}."
            )
    else:
        # STEP 5 -------------------------------------------------------------
        exponent_value = -raw_score
        exp_neg_z = math.exp(exponent_value) if exponent_value < 709 else None
        step5_lines = [
            "Formula: z = b + sum(w_i * x_i)",
            "         p(spam | x) = sigmoid(z) = 1 / (1 + e^(-z))",
            "",
            f"bias b = {bias:.8f}",
            "Substitute each feature push into z:",
            f"  z = {substitution_line} = {raw_score:.8f}",
            f"sum of feature pushes = {pushes:.8f}",
            "",
        ]
        if exp_neg_z is not None:
            step5_lines.extend(
                [
                    f"e^(-z) = e^({exponent_value:+.8f}) = {exp_neg_z:.8f}",
                    f"p(spam | x) = 1 / (1 + e^(-z)) = 1 / (1 + {exp_neg_z:.8f}) = {probability_spam:.8f}",
                ]
            )
        else:
            step5_lines.append(f"p(spam | x) = sigmoid(z) = {probability_spam:.8f}")
        step5_lines.extend(
            [
                "",
                f"p(not spam | x) = 1 - p(spam | x) = {probability_ham:.8f}",
            ]
        )
        step5 = "\n".join(step5_lines)
        # STEP 6 -------------------------------------------------------------
        threshold_relation = ">=" if probability_spam >= 0.5 else "<"
        step6 = (
            "Rule: if p(spam) >= 0.5 -> spam; otherwise not spam.\n"
            f"z = {raw_score:.8f}\n"
            "How the probabilities are calculated from the logit z (sigmoid):\n"
            f"  P(spam | message) = 1 / (1 + e^(-z)) = 1 / (1 + e^({-raw_score:.8f})) = {probability_spam:.6f}\n"
            f"  P(not spam | message) = 1 - P(spam | message) = {probability_ham:.6f}\n"
            f"Compare: P(spam) = {probability_spam:.4f} {threshold_relation} 0.5\n"
            f"P(spam | message) = {probability_spam:.4f} ({probability_spam * 100:.2f}%)\n"
            f"P(not spam | message) = {probability_ham:.4f} ({probability_ham * 100:.2f}%)\n"
            f"Selected class: {prediction['label']}\n"
            f"Confidence for selected class: {prediction['confidence']:.2f}%\n"
            f"Prediction: {prediction['label']}"
        )

    step5 += "\n\nNote: displayed decimals are rounded; the model uses full floating-point precision."

    return [
        _step(1, "CLEAN, NORMALIZE AND TOKENIZE", step1),
        _step(2, "TF-IDF FEATURES FROM TRAINING DATA", step2),
        _step(3, "KEEP WORDS THE MODEL KNOWS", step3),
        _step(4, "FEATURE VALUES AND LEARNED WEIGHTS", step4),
        _step(5, "APPLY THE MODEL FORMULA", step5),
        _step(6, "FINAL PREDICTION", step6),
    ]


def explain_linear(classifier, text: str) -> dict[str, Any]:
    """Explain Logistic Regression or calibrated Linear SVM on TF-IDF values."""
    prediction = classifier.predict_one(text)
    pipeline, vectorizer, model_step, tokens, unknown, feature_names, dense = _vectorize(classifier, text)
    weights, bias = classifier.get_linear_components()

    token_counts: dict[str, int] = {}
    for token in tokens:
        token_counts[token] = token_counts.get(token, 0) + 1
    idf_values = getattr(vectorizer, "idf_", None)
    active_items: list[dict] = []
    raw_score = float(bias)
    for index in np.flatnonzero(dense):
        idx = int(index)
        token = feature_names[idx]
        value = float(dense[idx])
        weight = float(weights[idx])
        contribution = value * weight
        raw_score += contribution
        term_count = max(1, int(token_counts.get(token, 1)))
        idf_value = float(idf_values[idx]) if idf_values is not None else None
        raw_tfidf = term_count * idf_value if idf_value is not None else None
        active_items.append(
            {
                "token": token,
                "term_count": term_count,
                "idf_value": idf_value,
                "raw_tfidf": raw_tfidf,
                "value": value,
                "weight": weight,
                "contribution": contribution,
            }
        )
    raw_norm_sq = sum(
        item["raw_tfidf"] ** 2 for item in active_items if item["raw_tfidf"] is not None
    )
    doc_tfidf_norm = math.sqrt(raw_norm_sq) if raw_norm_sq > 0 else 1.0
    training_docs = int(getattr(classifier, "train_size", 0) or 0)
    rows = [
        {
            "token": item["token"],
            "term_count": item["term_count"],
            "document_frequency": _document_frequency_from_idf(
                item["idf_value"], training_docs
            ),
            "idf": _round(item["idf_value"], 8) if item["idf_value"] is not None else None,
            "raw_tfidf": _round(item["raw_tfidf"], 8) if item["raw_tfidf"] is not None else None,
            "tfidf": _round(item["value"], 8),
            "weight": _round(item["weight"], 8),
            "contribution": _round(item["contribution"], 8),
        }
        for item in active_items
    ]

    rows.sort(key=lambda row: abs(row["contribution"]), reverse=True)
    rows_by_token = {row["token"]: row for row in rows}
    raw_tfidf_precise = {
        item["token"]: float(item["raw_tfidf"])
        for item in active_items
        if item["raw_tfidf"] is not None
    }
    top_spam = _top_terms(rows, "contribution", positive=True)
    top_not_spam = _top_terms(rows, "contribution", positive=False)
    # Use full-precision probabilities from the fitted pipeline for the
    # threshold comparisons and arithmetic trace.  The public `predict()`
    # contract rounds probabilities to 6 decimals for display/API.
    proba_classes = [str(label) for label in pipeline.classes_]
    full_probabilities = classifier.pipeline.predict_proba([text])[0]
    probability_spam = float(full_probabilities[proba_classes.index(SPAM)])
    probability_ham = float(full_probabilities[proba_classes.index(NOT_SPAM)])
    slogit = 1.0 / (1.0 + math.exp(-raw_score))
    known_tokens = [
        token for token in _known_in_message(tokens, vectorizer.vocabulary_)
        if token in rows_by_token
    ]
    weight_training_by_token = _build_weight_training_info_by_token(
        classifier, vectorizer, known_tokens
    )

    if classifier.kind == "logistic_regression":
        margin = None
        hinge = None
        weight_norm = None
        calibrated = False
        formula = "z = w · x + b\np(spam) = 1 / (1 + e^(-z))"
        notes = [
            "Positive weights push the logit towards spam; negative weights push towards not spam.",
            "The TF-IDF vectorizer is fitted inside the training pipeline, never on the test set.",
            "Displayed decimals are rounded; the final probabilities use full floating-point precision.",
        ]
    else:
        weight_norm = float(np.linalg.norm(weights))
        margin = abs(raw_score) / weight_norm if weight_norm > 0 else 0.0
        predicted_sign = 1.0 if prediction["label"] == SPAM else -1.0
        hinge = max(0.0, 1.0 - predicted_sign * raw_score)
        calibrated = True
        formula = "f(x) = w · x + b\nhinge = max(0, 1 - y·f(x))\ncalibrated P(spam) = sigmoid calibration"
        notes = [
            "The raw SVM output is a distance from the decision boundary, not a probability.",
            "CalibratedClassifierCV learns a sigmoid mapping from SVM scores to probabilities.",
            "The feature table uses the fitted linear SVM weights; confidence comes from calibration.",
            "The final class is chosen from calibrated probabilities; near the shifted threshold it can differ from the sign of raw f(x).",
            "Displayed decimals are rounded; the final probabilities use full floating-point precision.",
        ]

    calibration_params = (
        _svm_calibration_parameters(classifier)
        if classifier.kind == "linear_svm"
        else None
    )

    workflow = _linear_workflow(
        classifier=classifier,
        text=text,
        tokens=tokens,
        known_tokens=known_tokens,
        unknown_tokens=unknown,
        rows_by_token=rows_by_token,
        feature_names=feature_names,
        bias=float(bias),
        raw_score=float(raw_score),
        probability_spam=probability_spam,
        probability_ham=probability_ham,
        prediction=prediction,
        weight_norm=weight_norm,
        margin=margin,
        hinge=hinge,
        doc_tfidf_norm=doc_tfidf_norm,
        calibration_params=calibration_params,
        raw_tfidf_precise=raw_tfidf_precise,
        weight_training_by_token=weight_training_by_token,
    )
    workflow_text = "\n\n".join(
        f"STEP {step['step']}: {step['title']}\n{step['body']}" for step in workflow
    )

    calculation_lines = [
        f"{classifier.display_name} - ACTUAL CALCULATION",
        "",
        f"bias b = {bias:.8f}",
        f"sum of pushes = {sum(row['contribution'] for row in rows):.8f}",
        f"raw score = {raw_score:.8f}",
        f"P(spam) = {probability_spam:.6f}",
        f"P(not spam) = {probability_ham:.6f}",
        f"label = {prediction['label']}",
    ]
    if calibrated:
        calculation_lines.extend(
            [
                f"||w|| = {weight_norm:.8f}",
                f"geometric margin = {margin:.8f}",
                f"hinge loss = {hinge:.8f}",
            ]
        )

    result = _base_result(classifier, text, tokens, unknown, prediction)
    result.update(
        {
            "algorithm": {
                "feature_type": "TF-IDF",
                "classifier": (
                    "LogisticRegression"
                    if classifier.kind == "logistic_regression"
                    else "LinearSVC + CalibratedClassifierCV"
                ),
                "bias": _round(bias),
                "weight_norm": None if weight_norm is None else _round(weight_norm),
                "calibrated_probability": calibrated,
            },
            "bias": _round(bias),
            "decision_score": _round(raw_score),
            "margin": None if margin is None else _round(margin),
            "hinge_loss": None if hinge is None else _round(hinge),
            "sigmoid_of_score": _round(slogit),
            "feature_rows": rows,
            "top_spam": top_spam,
            "top_not_spam": top_not_spam,
            "formula": formula,
            "workflow": workflow,
            "workflow_text": workflow_text,
            "calculation": "\n".join(calculation_lines),
            "notes": notes,
        }
    )
    return result


def explain_classifier(classifier, text: str) -> dict[str, Any]:
    """Dispatch to the correct model explanation.

    This is the function called by BaseSpamClassifier.explain().
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Message must be a non-empty string.")
    if classifier.kind == "naive_bayes":
        return explain_naive_bayes(classifier, text)
    if classifier.kind in {"logistic_regression", "linear_svm"}:
        return explain_linear(classifier, text)
    raise ValueError(f"Unknown classifier kind: {classifier.kind}")
