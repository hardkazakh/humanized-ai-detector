import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from detector.utils.logging_setup import setup_logger

logger = setup_logger("preprocess")


def clean_text(text):
    """
    Normalize and clean raw text.

    This function performs basic text normalization and cleaning:
    - Unicode normalization (NFKC)
    - Removal of URLs
    - Removal of HTML tags
    - Normalization of whitespace

    Args:
        text: Raw input text string.

    Returns:
        Cleaned and normalized text string.
    """
    try:
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"<.*?>", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()
    except Exception:
        logger.exception("Failed to clean text")
        raise


def count_words(text):
    """
    Count the number of alphabetic words in a text.

    Only tokens consisting of English alphabetic characters
    are counted. This feature can be used as a simple
    stylistic or length-based signal.

    Args:
        text: Input text string.

    Returns:
        Number of alphabetic words in the text.
    """
    try:
        return len(re.findall(r"[A-Za-z]+", text))
    except Exception:
        logger.exception("Failed to count words")
        raise


def preprocess_data(
    df,
    text_col,
    label_col,
    test_size,
    random_state,
):
    """
    Perform full preprocessing and dataset splitting.

    Pipeline steps:
    1. Copy input DataFrame to avoid side effects
    2. Clean raw text column
    3. Compute text length feature
    4. Split dataset into stratified train/test subsets

    Args:
        df: Input pandas DataFrame containing raw data.
        text_col: Name of the column with raw text.
        label_col: Name of the label column.
        test_size: Proportion of samples used for the test split.
        random_state: Random seed for reproducibility.

    Returns:
        train_df: Preprocessed training DataFrame.
        test_df: Preprocessed test DataFrame.
    """
    try:
        logger.info("Starting preprocessing")

        df = df.copy()

        logger.info("Cleaning text column: %s", text_col)
        df["clean_text"] = df[text_col].astype(str).apply(clean_text)

        logger.info("Computing text length feature")
        df["text_length"] = df["clean_text"].apply(count_words)

        logger.info("Splitting dataset")
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=df[label_col],
        )

        logger.info(
            "Split completed | train=%d | test=%d",
            len(train_df),
            len(test_df),
        )

        return train_df, test_df

    except Exception:
        logger.exception("Preprocessing failed")
        raise


def save_splits(train_df, test_df, output_dir):
    """
    Save preprocessed train and test splits to disk.

    The datasets are saved in JSON Lines (JSONL) format,
    which is convenient for large-scale NLP pipelines.

    Args:
        train_df: Preprocessed training DataFrame.
        test_df: Preprocessed test DataFrame.
        output_dir: Directory where the datasets will be saved.

    Returns:
        None
    """
    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        train_df.to_json(
            output_path / "train_set.jsonl",
            orient="records",
            lines=True,
            force_ascii=False,
        )

        test_df.to_json(
            output_path / "test_set.jsonl",
            orient="records",
            lines=True,
            force_ascii=False,
        )

        logger.info("Datasets successfully saved to %s", output_dir)

    except Exception:
        logger.exception("Failed to save datasets")
        raise
