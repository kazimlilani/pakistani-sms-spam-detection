"""Text preprocessing shared by all three classifiers.

The lecture's tokenizer is intentionally simple:
  * lowercase the text
  * strip punctuation (it acts as a separator)
  * drop single-character tokens such as "a"
  * keep repeated words as separate tokens (no deduplication, no stopword removal)

Scikit-learn's vectorizers receive this same regular expression, so the
tokens shown in the explanation panel are the tokens the model actually saw.
"""

from __future__ import annotations

import re

from config import TOKEN_PATTERN

TOKEN_RE = re.compile(TOKEN_PATTERN, flags=re.UNICODE)


def tokenize_text(text: str) -> list[str]:
    """Return the model-visible tokens for one message.

    Examples
    --------
    >>> tokenize_text("WIN a free prize!!")
    ['win', 'free', 'prize']
    >>> tokenize_text("Rs. 50,000 is NOT free")
    ['rs', '50', '000', 'is', 'not', 'free']
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return TOKEN_RE.findall(text.lower())


def describe_preprocessing(text: str) -> dict:
    """Useful for a teaching notebook or a debug print."""
    lowered = text.lower()
    tokens = tokenize_text(text)
    return {
        "original": text,
        "lowercase": lowered,
        "tokens": tokens,
        "token_count": len(tokens),
        "rule": "lowercase + Unicode word tokens of 2+ characters",
    }
