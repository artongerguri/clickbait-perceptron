"""Load Webis-Clickbait-17 news posts using the published partition boundaries.

The compact CSVs contain postText and official binary truthClass annotations.
Training-only cleanup removes empty posts, repeated normalized texts, and texts
also present in the test inputs. Test labels are not used for this cleanup, and
every official test record is retained.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocessing import normalized_text_lower

HEADLINE_COL = "text"
LABEL_COL = "clickbait"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PATH = DATA_DIR / "webis17_train.csv"
TEST_PATH = DATA_DIR / "webis17_test.csv"


def _read_frame(path: str | Path) -> pd.DataFrame:
    # Empty postText is meaningful missing input in the official benchmark, not
    # a reason to silently remove a test record. Literal "NA" is text as well.
    df = pd.read_csv(path, keep_default_na=False, dtype={"id": str})
    missing = {HEADLINE_COL, LABEL_COL} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {missing}")
    if df.empty or not df[LABEL_COL].isin([0, 1]).all():
        raise ValueError("A dataset must be nonempty and contain binary labels 0/1.")
    if not df[HEADLINE_COL].map(lambda text: isinstance(text, str)).all():
        raise ValueError("Post text must contain strings.")
    return df


def load_dataset(path: str | Path = DEFAULT_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Load post texts and binary labels from a text-only CSV.

    Returns
    -------
    headlines : np.ndarray[str]
    labels    : np.ndarray[int]  (0/1)
    """
    df = _read_frame(path)
    headlines = df[HEADLINE_COL].to_numpy(dtype=str)
    labels = df[LABEL_COL].astype(int).to_numpy()
    return headlines, labels


def load_benchmark(train_path=DEFAULT_PATH, test_path=TEST_PATH):
    """Return cleaned training inputs, the complete official test set, and audit.

    The duplicate policy is fixed before evaluating models. Matching uses only
    normalized, lowercased input text; it never inspects held-out labels.
    """
    train, test = _read_frame(train_path), _read_frame(test_path)
    for frame in (train, test):
        if "id" not in frame or frame["id"].eq("").any() or frame["id"].duplicated().any():
            raise ValueError("Each official partition must have unique, nonempty IDs.")
    if set(train["id"]) & set(test["id"]):
        raise ValueError("Training and test IDs must be disjoint.")
    train_keys = train[HEADLINE_COL].map(normalized_text_lower)
    test_keys = test[HEADLINE_COL].map(normalized_text_lower)
    nonempty_test_keys = set(test_keys) - {""}
    empty = train_keys.eq("")
    overlap = train_keys.isin(nonempty_test_keys)
    repeated = train_keys.duplicated() & ~empty & ~overlap
    cleaned = train.loc[~(empty | overlap | repeated)]
    audit = {
        "name": "Webis-Clickbait-17",
        "input": "postText (news teaser text); official truthClass labels",
        "official_train_samples": len(train),
        "official_test_samples": len(test),
        "removed_empty_train_posts": int(empty.sum()),
        "removed_train_posts_matching_test_text": int(overlap.sum()),
        "removed_repeated_train_posts": int(repeated.sum()),
        "test_posts_with_training_text_before_cleanup": int(test_keys.isin(set(train_keys) - {""}).sum()),
        "empty_test_posts_retained": int(test_keys.eq("").sum()),
        "policy": "Remove empty/repeated training text and training text also occurring in test inputs; retain all official test records. Test labels are not consulted.",
    }
    return (cleaned[HEADLINE_COL].to_numpy(dtype=str), test[HEADLINE_COL].to_numpy(dtype=str),
            cleaned[LABEL_COL].to_numpy(dtype=int), test[LABEL_COL].to_numpy(dtype=int), audit)


def dataset_summary(headlines: np.ndarray, labels: np.ndarray) -> dict:
    """Compute descriptive statistics used in the EDA / documentation."""
    word_counts = np.array([len(str(h).split()) for h in headlines])
    pos = int((labels == 1).sum())
    neg = int((labels == 0).sum())
    return {
        "n_samples": int(len(headlines)),
        "n_clickbait": pos,
        "n_non_clickbait": neg,
        "clickbait_ratio": round(pos / len(headlines), 4),
        "avg_words": round(float(word_counts.mean()), 2),
        "min_words": int(word_counts.min()),
        "max_words": int(word_counts.max()),
    }


def split(
    headlines: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/test split (preserves the class balance)."""
    return train_test_split(
        headlines,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
