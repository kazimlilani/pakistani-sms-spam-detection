"""Project-wide paths and constants.

Everything that the three models, the evaluation script and the Flask app
need to agree on lives here.  Keeping the paths in one place makes the
project easy to move and easy to explain in class.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
WEB_DIR = BASE_DIR / "web"

LABELED_CSV = DATA_DIR / "sms_labeled_100.csv"
UNLABELED_CSV = DATA_DIR / "sms_unlabeled_50.csv"
# Optional extra labeled evaluation-only records.  They are never used for
# training, validation, vocabulary, IDF or calibration.
SUPPLEMENTARY_TEST_CSV = DATA_DIR / "sms_supplementary_test_labeled.csv"

RANDOM_STATE = 42
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20
TEST_FRACTION = 0.20
CV_FOLDS = 5

# A token must occur in at least this many training messages to enter the
# feature vocabulary.  With only 60 training rows this prevents one-off names
# and typos from creating hundreds of noisy features.
MIN_DOCUMENT_FREQUENCY = 2

SPAM = "spam"
NOT_SPAM = "not spam"

# The shared tokenizer keeps word-like tokens of at least two characters.
# It is Unicode-aware, so Urdu words are preserved as tokens.
TOKEN_PATTERN = r"(?u)\b\w\w+\b"

MODEL_ORDER = ("naive_bayes", "logistic_regression", "linear_svm")

MODEL_FILES = {
    "naive_bayes": MODEL_DIR / "naive_bayes.joblib",
    "logistic_regression": MODEL_DIR / "logistic_regression.joblib",
    "linear_svm": MODEL_DIR / "linear_svm.joblib",
}

METADATA_FILE = MODEL_DIR / "metadata.json"


def ensure_directories() -> None:
    """Create runtime directories before saving models or reports."""
    for directory in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
