"""Reusable text preprocessing utilities for fake news detection."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "fake_news_sample.csv"
DEFAULT_PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_processed.csv"
DEFAULT_TEXT_COLUMNS: tuple[str, ...] = ("title", "text")

# Keep negations because they carry strong semantic signal for fake-news claims.
NEGATION_WORDS: set[str] = {"not", "no", "nor", "never"}


@lru_cache(maxsize=1)
def _build_nlp_resources() -> tuple[set[str], WordNetLemmatizer]:
    """Load and cache stopwords + lemmatizer resources."""

    for package in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{package}")
        except LookupError:
            nltk.download(package, quiet=True)

    stop_words = set(stopwords.words("english")) - NEGATION_WORDS
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for dataset preprocessing."""

    input_path: Path = DEFAULT_RAW_DATA_PATH
    output_path: Path = DEFAULT_PROCESSED_DATA_PATH
    text_columns: tuple[str, ...] = DEFAULT_TEXT_COLUMNS
    output_column: str = "clean_text"


def clean_text(text: object) -> str:
    """Normalize text with stopword removal and lemmatization."""

    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    stop_words, lemmatizer = _build_nlp_resources()

    normalized = str(text).lower()
    normalized = re.sub(r"http\S+|www\S+|https\S+", " ", normalized)
    normalized = re.sub(r"<.*?>", " ", normalized)
    normalized = re.sub(r"[^a-z\s]", " ", normalized)
    tokens = normalized.split()

    cleaned_tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in stop_words and len(token) > 1
    ]
    return " ".join(cleaned_tokens)


def combine_text_columns(df: pd.DataFrame, text_columns: Sequence[str]) -> pd.Series:
    """Combine the configured text columns into one string column."""

    available_columns = [column for column in text_columns if column in df.columns]
    if not available_columns:
        raise ValueError(
            "None of the requested text columns were found in the input data: "
            f"{', '.join(text_columns)}"
        )

    return df[available_columns].fillna("").astype(str).agg(" ".join, axis=1)


def preprocess_dataframe(
    df: pd.DataFrame,
    text_columns: Sequence[str] = DEFAULT_TEXT_COLUMNS,
    output_column: str = "clean_text",
) -> pd.DataFrame:
    """Return a copy of the frame with a cleaned text column added."""

    processed = df.copy()
    processed["combined_text"] = combine_text_columns(processed, text_columns)
    processed[output_column] = processed["combined_text"].map(clean_text)
    return processed


def load_raw_data(input_path: Path) -> pd.DataFrame:
    """Load the raw dataset from disk."""

    if not input_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {input_path}")
    return pd.read_csv(input_path)


def save_processed_data(df: pd.DataFrame, output_path: Path) -> None:
    """Persist the processed dataset to disk."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def run_preprocessing(config: PreprocessingConfig) -> Path:
    """Run the preprocessing pipeline end-to-end."""

    raw_frame = load_raw_data(config.input_path)
    processed_frame = preprocess_dataframe(
        raw_frame,
        text_columns=config.text_columns,
        output_column=config.output_column,
    )
    save_processed_data(processed_frame, config.output_path)
    return config.output_path


class TextPreprocessor:
    """Backward-compatible wrapper used by older scripts."""

    def __init__(self, text_columns: Sequence[str] | None = None):
        self.text_columns = tuple(text_columns or DEFAULT_TEXT_COLUMNS)

    def clean_text(self, text: object) -> str:
        return clean_text(text)

    def processing_pipeline(self, text: object) -> str:
        return clean_text(text)

    def preprocess_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "text",
        target_column: str = "clean_text",
    ) -> pd.DataFrame:
        return preprocess_dataframe(df, text_columns=(text_column,), output_column=target_column)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess raw fake news data.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_DATA_PATH,
        help="Path to the raw CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PROCESSED_DATA_PATH,
        help="Path where the processed CSV should be written.",
    )
    parser.add_argument(
        "--text-columns",
        nargs="+",
        default=list(DEFAULT_TEXT_COLUMNS),
        help="One or more columns to combine before cleaning.",
    )
    parser.add_argument(
        "--output-column",
        default="clean_text",
        help="Name of the cleaned text column.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    config = PreprocessingConfig(
        input_path=args.input,
        output_path=args.output,
        text_columns=tuple(args.text_columns),
        output_column=args.output_column,
    )
    run_preprocessing(config)
    print(f"Processed data saved to {config.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
