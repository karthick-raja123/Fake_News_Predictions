"""Dataset balancing utility for fake news classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.utils import resample, shuffle


def class_distribution(df: pd.DataFrame, label_column: str) -> dict[str, Any]:
    """Return class counts and percentages for the label column."""

    counts = df[label_column].value_counts().sort_index()
    total = int(len(df))
    percentages = ((counts / total) * 100).round(2)

    return {
        "total_rows": total,
        "counts": {str(k): int(v) for k, v in counts.items()},
        "percentages": {str(k): float(v) for k, v in percentages.items()},
    }


def balance_dataset(
    df: pd.DataFrame,
    label_column: str = "label",
    method: str = "oversample",
    random_state: int = 42,
) -> pd.DataFrame:
    """Balance a binary dataset using undersampling or oversampling."""

    label_counts = df[label_column].value_counts()
    if len(label_counts) != 2:
        raise ValueError("Balancing utility currently supports binary labels only.")

    majority_label = label_counts.idxmax()
    minority_label = label_counts.idxmin()

    majority_df = df[df[label_column] == majority_label]
    minority_df = df[df[label_column] == minority_label]

    if method == "undersample":
        majority_resampled = resample(
            majority_df,
            replace=False,
            n_samples=len(minority_df),
            random_state=random_state,
        )
        balanced_df = pd.concat([majority_resampled, minority_df], axis=0)
    elif method == "oversample":
        minority_resampled = resample(
            minority_df,
            replace=True,
            n_samples=len(majority_df),
            random_state=random_state,
        )
        balanced_df = pd.concat([majority_df, minority_resampled], axis=0)
    else:
        raise ValueError("method must be one of: oversample, undersample")

    balanced_df = shuffle(balanced_df, random_state=random_state).reset_index(drop=True)
    return balanced_df


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Balance fake news dataset using under/over sampling."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input CSV path")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path")
    parser.add_argument("--label-column", default="label", help="Label column name")
    parser.add_argument(
        "--method",
        choices=["oversample", "undersample"],
        default="oversample",
        help="Balancing strategy",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    df = pd.read_csv(args.input)
    if args.label_column not in df.columns:
        raise ValueError(f"Missing label column: {args.label_column}")

    before_stats = class_distribution(df, args.label_column)
    balanced_df = balance_dataset(
        df,
        label_column=args.label_column,
        method=args.method,
        random_state=args.random_state,
    )
    after_stats = class_distribution(balanced_df, args.label_column)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    balanced_df.to_csv(args.output, index=False)

    print("Before stats:")
    print(json.dumps(before_stats, indent=2))
    print("After stats:")
    print(json.dumps(after_stats, indent=2))
    print(f"Balanced data written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
