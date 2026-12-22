"""Multinomial Naive Bayes — the probability model for word counts.

Lecture explanation
-------------------
1. Convert every message into a Bag-of-Words count vector.
2. For each class c (spam / not spam), count every vocabulary word.
3. Add Laplace smoothing so unseen words never receive probability zero:

       P(w | c) = (count(w, c) + alpha) / (totalWords(c) + alpha * |V|)

4. For a new document, add the log probabilities of its words to the class
   log-prior:

       score(c) = log P(c) + sum count(w) * log P(w | c)

5. The class with the higher score wins.  We also turn the two scores into
   normalised probabilities with a numerically stable softmax.

The vectorizer is inside the pipeline, so the vocabulary is learned from the
training split only.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from config import MIN_DOCUMENT_FREQUENCY, RANDOM_STATE, TOKEN_PATTERN
from classifiers.base import BaseSpamClassifier


class NaiveBayesClassifier(BaseSpamClassifier):
    kind = "naive_bayes"
    display_name = "Naive Bayes"
    feature_type = "Bag of Words (raw counts)"
    summary = (
        "Counts words, applies Laplace smoothing, adds log likelihoods and "
        "class priors, then chooses the class with the highest posterior score."
    )

    def __init__(self, alpha: float = 0.5) -> None:
        super().__init__()
        self.alpha = alpha

        # CountVectorizer does the lowercase / 2+ character tokenisation.
        # Keeping negation words such as "not" and "no" is important here.
        # min_df=2 is fitted from the training fold only and drops one-off
        # noise tokens, which is important with just 60 training messages.
        self.pipeline = Pipeline(
            steps=[
                (
                    "vectorizer",
                    CountVectorizer(
                        lowercase=True,
                        token_pattern=TOKEN_PATTERN,
                        ngram_range=(1, 1),
                        min_df=MIN_DOCUMENT_FREQUENCY,
                        stop_words=None,
                    ),
                ),
                ("classifier", MultinomialNB(alpha=self.alpha)),
            ]
        )

    def get_hyperparameters(self) -> dict:
        return {
            "alpha": self.alpha,
            "vectorizer": "CountVectorizer",
            "token_pattern": TOKEN_PATTERN,
            "min_df": MIN_DOCUMENT_FREQUENCY,
            "random_state": RANDOM_STATE,
        }
