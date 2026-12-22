"""Load, validate and split the two CSV datasets.

The labelled file must contain exactly:
  - 100 messages
  - 50 `spam` and 50 `not spam`
  - no duplicate messages

The unlabelled file must contain exactly 50 messages with no `label` column.
The two files must not share an exact message.

The split is stratified and reproducible:
  60 messages training, 20 validation, 20 test (30/10/10 spam, 30/10/10 ham).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    LABELED_CSV,
    NOT_SPAM,
    RANDOM_STATE,
    SPAM,
    SUPPLEMENTARY_TEST_CSV,
    UNLABELED_CSV,
)

LABEL_ALIASES = {
    "ham": NOT_SPAM,
    "not_spam": NOT_SPAM,
    "notspam": NOT_SPAM,
    "legitimate": NOT_SPAM,
    "legit": NOT_SPAM,
    "normal": NOT_SPAM,
    "spam": SPAM,
}


class DataValidationError(ValueError):
    """Raised when a CSV does not satisfy the teaching dataset contract."""


@dataclass(frozen=True)
class DatasetSplit:
    """The three dataframes used throughout the project."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    @property
    def train_texts(self) -> list[str]:
        return self.train["message"].tolist()

    @property
    def validation_texts(self) -> list[str]:
        return self.validation["message"].tolist()

    @property
    def test_texts(self) -> list[str]:
        return self.test["message"].tolist()

    @property
    def train_labels(self) -> list[str]:
        return self.train["label"].tolist()

    @property
    def validation_labels(self) -> list[str]:
        return self.validation["label"].tolist()

    @property
    def test_labels(self) -> list[str]:
        return self.test["label"].tolist()

    def summary(self) -> dict:
        def counts(frame: pd.DataFrame) -> dict:
            return {
                "total": int(len(frame)),
                "spam": int((frame["label"] == SPAM).sum()),
                "not_spam": int((frame["label"] == NOT_SPAM).sum()),
            }

        return {
            "train": counts(self.train),
            "validation": counts(self.validation),
            "test": counts(self.test),
        }


def _normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    return frame


def _normalise_labels(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.lower()
    return cleaned.map(lambda value: LABEL_ALIASES.get(value, value))


def _normalise_messages(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def _check_unique(messages: Iterable[str], dataset_name: str) -> None:
    framed = pd.Series(list(messages), dtype="string")
    duplicates = framed[framed.duplicated(keep=False)]
    if not duplicates.empty:
        sample = ", ".join(duplicates.head(3).tolist())
        raise DataValidationError(
            f"{dataset_name} contains duplicate messages, for example: {sample}"
        )


def load_labeled_data(path=LABELED_CSV) -> pd.DataFrame:
    """Read and validate the 100-message labelled dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Labelled dataset not found: {path}\n"
            "Run the CSV export or place sms_labeled_100.csv in the data folder."
        )

    frame = _normalise_columns(pd.read_csv(path, encoding="utf-8-sig"))
    required = {"message", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise DataValidationError(
            f"{path.name} is missing required column(s): {sorted(missing)}"
        )

    frame["message"] = _normalise_messages(frame["message"])
    frame["label"] = _normalise_labels(frame["label"])
    frame = frame[["message", "label"]].copy()

    if frame["message"].eq("").any():
        raise DataValidationError("Labelled data contains an empty message.")
    if frame["label"].isna().any():
        raise DataValidationError("Labelled data contains an empty label.")
    unexpected = sorted(set(frame["label"]) - {SPAM, NOT_SPAM})
    if unexpected:
        raise DataValidationError(
            f"Unexpected labels {unexpected}; expected only {SPAM!r} and {NOT_SPAM!r}."
        )
    if len(frame) != 100:
        raise DataValidationError(f"Expected exactly 100 labelled messages, got {len(frame)}.")
    spam_count = int((frame["label"] == SPAM).sum())
    ham_count = int((frame["label"] == NOT_SPAM).sum())
    if spam_count != 50 or ham_count != 50:
        raise DataValidationError(
            f"Expected 50/50 classes, got spam={spam_count}, not spam={ham_count}."
        )
    _check_unique(frame["message"].str.casefold().tolist(), "Labelled data")
    return frame.reset_index(drop=True)


def load_unlabeled_data(path=UNLABELED_CSV, labeled: pd.DataFrame | None = None) -> pd.DataFrame:
    """Read and validate the 50-message prediction-only dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Unlabelled dataset not found: {path}\n"
            "Run the CSV export or place sms_unlabeled_50.csv in the data folder."
        )

    frame = _normalise_columns(pd.read_csv(path, encoding="utf-8-sig"))
    if "message" not in frame.columns:
        raise DataValidationError(f"{path.name} must contain a 'message' column.")
    if "label" in frame.columns:
        raise DataValidationError(
            "The unlabelled CSV must not contain a label column. "
            "Its intended classes must stay hidden."
        )

    frame["message"] = _normalise_messages(frame["message"])
    frame = frame[["message"]].copy()
    if frame["message"].eq("").any():
        raise DataValidationError("Unlabelled data contains an empty message.")
    if len(frame) != 50:
        raise DataValidationError(f"Expected exactly 50 unlabelled messages, got {len(frame)}.")
    _check_unique(frame["message"].str.casefold().tolist(), "Unlabelled data")

    if labeled is not None:
        labeled_set = set(labeled["message"].str.casefold())
        overlaps = [message for message in frame["message"] if message.casefold() in labeled_set]
        if overlaps:
            raise DataValidationError(
                "The unlabelled dataset overlaps the labelled dataset, e.g.: "
                + ", ".join(overlaps[:3])
            )
    return frame.reset_index(drop=True)


def load_supplementary_test_data(
    path=SUPPLEMENTARY_TEST_CSV,
    labeled: pd.DataFrame | None = None,
    unlabeled: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load optional extra labeled evaluation-only messages.

    These examples are never used for training, validation, vocabulary, IDF or
    calibration.  They only extend the held-out evaluation set so the records
    can include real error types such as False Negatives.  If the file does not
    exist, evaluation proceeds with the original test split only.
    """
    if not Path(path).exists():
        return pd.DataFrame(columns=["message", "label"])

    frame = _normalise_columns(pd.read_csv(path, encoding="utf-8-sig"))
    required = {"message", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise DataValidationError(
            f"{Path(path).name} is missing required column(s): {sorted(missing)}"
        )
    frame["message"] = _normalise_messages(frame["message"])
    frame["label"] = _normalise_labels(frame["label"])
    frame = frame[["message", "label"]].copy()
    if frame["message"].eq("").any():
        raise DataValidationError("Supplementary test data contains an empty message.")
    unexpected = sorted(set(frame["label"]) - {SPAM, NOT_SPAM})
    if unexpected:
        raise DataValidationError(
            f"Unexpected supplementary labels {unexpected}; expected {SPAM!r} or {NOT_SPAM!r}."
        )
    _check_unique(frame["message"].str.casefold().tolist(), "Supplementary test data")

    normalized = set(frame["message"].str.casefold())
    if labeled is not None:
        overlap = normalized & set(labeled["message"].str.casefold())
        if overlap:
            raise DataValidationError(
                "Supplementary test data overlaps the labelled dataset, e.g.: "
                + ", ".join(list(overlap)[:3])
            )
    if unlabeled is not None:
        overlap = normalized & set(unlabeled["message"].str.casefold())
        if overlap:
            raise DataValidationError(
                "Supplementary test data overlaps the unlabelled dataset, e.g.: "
                + ", ".join(list(overlap)[:3])
            )
    return frame.reset_index(drop=True)


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper used by the evaluation script and Flask service."""
    labeled = load_labeled_data()
    unlabeled = load_unlabeled_data(labeled=labeled)
    return labeled, unlabeled


def split_labeled_data(labeled: pd.DataFrame) -> DatasetSplit:
    """Create the same stratified 60/20/20 split for every model."""
    train_df, remainder_df = train_test_split(
        labeled,
        test_size=0.40,
        random_state=RANDOM_STATE,
        stratify=labeled["label"],
    )
    validation_df, test_df = train_test_split(
        remainder_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=remainder_df["label"],
    )
    return DatasetSplit(
        train=train_df.reset_index(drop=True),
        validation=validation_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )


def describe_dataset(labeled: pd.DataFrame, unlabeled: pd.DataFrame, split: DatasetSplit | None = None) -> dict:
    """Return small JSON-friendly metadata for the dashboard."""
    description = {
        "labeled_total": int(len(labeled)),
        "labeled_spam": int((labeled["label"] == SPAM).sum()),
        "labeled_not_spam": int((labeled["label"] == NOT_SPAM).sum()),
        "unlabeled_total": int(len(unlabeled)),
        "duplicate_labeled": int(labeled["message"].duplicated().sum()),
        "duplicate_unlabeled": int(unlabeled["message"].duplicated().sum()),
    }
    if split is not None:
        description["split"] = split.summary()
    return description


def print_dataset_report(labeled: pd.DataFrame, unlabeled: pd.DataFrame, split: DatasetSplit) -> None:
    """A readable report for the teacher's terminal."""
    print("=" * 72)
    print("DATASET VALIDATION")
    print("=" * 72)
    print(f"Labelled rows      : {len(labeled)}")
    print(f"  spam             : {(labeled['label'] == SPAM).sum()}")
    print(f"  not spam         : {(labeled['label'] == NOT_SPAM).sum()}")
    print(f"Unlabelled rows    : {len(unlabeled)} (no labels, prediction only)")
    print("Stratified split   :")
    for name, frame in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        print(
            f"  {name:<10} {len(frame):>3} rows  "
            f"({(frame['label'] == SPAM).sum()} spam / "
            f"{(frame['label'] == NOT_SPAM).sum()} not spam)"
        )
    print()


if __name__ == "__main__":
    labeled, unlabeled = load_datasets()
    splits = split_labeled_data(labeled)
    print_dataset_report(labeled, unlabeled, splits)
