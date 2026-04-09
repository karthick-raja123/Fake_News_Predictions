"""
Production-ready TF-IDF + Logistic Regression pipeline for fake news classification.

Features:
- TfidfVectorizer with optimized hyperparameters
- Logistic Regression with balanced class weights
- Comprehensive evaluation metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrix)
- Cross-validation for robust scoring
- Model persistence with joblib
- Production-ready pipeline serialization
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    classification_report,
)
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.preprocessing import clean_text, combine_text_columns, PreprocessingConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "fake_news_sample.csv"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "models" / "saved" / "baseline"


@dataclass(frozen=True)
class TfidfConfig:
    """TF-IDF vectorizer hyperparameters."""

    max_features: int = 5000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 1  # min document frequency
    max_df: float = 1.0  # max document frequency ratio
    sublinear_tf: bool = True


@dataclass(frozen=True)
class LogisticRegressionConfig:
    """Logistic Regression hyperparameters."""

    C: float = 1.0  # Inverse regularization strength
    max_iter: int = 1000
    class_weight: str = "balanced"  # Handle class imbalance
    solver: str = "lbfgs"
    random_state: int = 42


@dataclass(frozen=True)
class TrainingConfig:
    """Overall training configuration."""

    data_path: Path = DEFAULT_DATA_PATH
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    tfidf_config: TfidfConfig = TfidfConfig()
    lr_config: LogisticRegressionConfig = LogisticRegressionConfig()


class BaselineModelTrainer:
    """Trains and evaluates TF-IDF + Logistic Regression pipeline."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.artifacts_dir = Path(config.artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Build pipeline
        self.vectorizer = TfidfVectorizer(**asdict(config.tfidf_config))
        self.classifier = LogisticRegression(**asdict(config.lr_config))
        self.pipeline = Pipeline([("tfidf", self.vectorizer), ("lr", self.classifier)])

        self.metrics: dict[str, Any] = {}

    def load_and_prepare_data(
        self, data_path: Path | None = None
    ) -> tuple[pd.Series, np.ndarray]:
        """Load dataset, clean text, and prepare features."""
        data_path = data_path or self.config.data_path
        print(f"Loading data from: {data_path}")

        df = pd.read_csv(data_path)

        # Combine title and text
        X = combine_text_columns(df, ("title", "text"))

        # Clean text
        print("Cleaning text...")
        X_cleaned = X.apply(clean_text)

        # Extract labels
        y = df["label"].values

        print(f"Dataset shape: {X_cleaned.shape[0]} samples, {len(np.unique(y))} classes")
        print(f"Class distribution:\n{pd.Series(y).value_counts(normalize=True)}")

        return X_cleaned, y

    def train(self, X: pd.Series, y: np.ndarray) -> dict[str, Any]:
        """Train model and evaluate on test set."""
        print("\n" + "=" * 70)
        print("TRAINING: TF-IDF + Logistic Regression")
        print("=" * 70)

        # Split data with stratification to preserve class distribution
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )

        print(f"\nTrain set size: {len(X_train)} | Test set size: {len(X_test)}")
        print(f"Train class distribution:\n{pd.Series(y_train).value_counts(normalize=True)}")

        # Fit pipeline
        print("\nFitting TF-IDF vectorizer...")
        self.pipeline.fit(X_train, y_train)

        # Cross-validation on training set
        print(f"\nCross-validation ({self.config.cv_folds} folds)...")
        cv_scores = cross_val_score(
            self.pipeline,
            X_train,
            y_train,
            cv=StratifiedKFold(
                n_splits=self.config.cv_folds, random_state=self.config.random_state, shuffle=True
            ),
            scoring="f1_weighted",
        )
        print(f"CV F1 scores: {cv_scores}")
        print(f"CV mean F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Evaluate on test set
        print("\n" + "=" * 70)
        print("EVALUATION: Test Set Performance")
        print("=" * 70)

        y_pred = self.pipeline.predict(X_test)
        y_pred_proba = self.pipeline.predict_proba(X_test)[:, 1]

        # Compute metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted")
        recall = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        cm = confusion_matrix(y_test, y_pred)

        print(f"\nAccuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")

        print(f"\nConfusion Matrix:")
        print(cm)

        print(f"\nDetailed Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

        # Store metrics
        self.metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
            "confusion_matrix": cm.tolist(),
            "cv_f1_mean": float(cv_scores.mean()),
            "cv_f1_std": float(cv_scores.std()),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "n_features": len(self.vectorizer.get_feature_names_out()),
        }

        return self.metrics

    def save_model(self) -> dict[str, Path]:
        """Save pipeline, config, and metrics using joblib."""
        print("\n" + "=" * 70)
        print("SAVING MODEL ARTIFACTS")
        print("=" * 70)

        # Save pipeline (vectorizer + classifier)
        pipeline_path = self.artifacts_dir / "model.joblib"
        joblib.dump(self.pipeline, pipeline_path, compress=3)
        print(f"✓ Pipeline saved: {pipeline_path}")

        # Save configuration
        config_path = self.artifacts_dir / "config.json"
        config_dict = {
            "tfidf": asdict(self.config.tfidf_config),
            "logistic_regression": asdict(self.config.lr_config),
            "labels": {"0": "Fake", "1": "Real"},
        }
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)
        print(f"✓ Config saved: {config_path}")

        # Save metrics
        metrics_path = self.artifacts_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"✓ Metrics saved: {metrics_path}")

        return {
            "pipeline": pipeline_path,
            "config": config_path,
            "metrics": metrics_path,
        }

    def load_and_predict(self, text_samples: list[str]) -> dict[str, Any]:
        """Load model and make predictions on new samples."""
        pipeline_path = self.artifacts_dir / "model.joblib"
        pipeline = joblib.load(pipeline_path)

        predictions = []
        for text in text_samples:
            cleaned_text = clean_text(text)
            pred = pipeline.predict([cleaned_text])[0]
            prob = pipeline.predict_proba([cleaned_text])[0]
            predictions.append(
                {
                    "text": text,
                    "label": "Real" if pred == 1 else "Fake",
                    "confidence": float(max(prob)),
                    "probabilities": {"fake": float(prob[0]), "real": float(prob[1])},
                }
            )

        return predictions


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression fake news classifier"
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to CSV data file (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help=f"Directory to save model artifacts (default: {DEFAULT_ARTIFACTS_DIR})",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=5000,
        help="Max features for TF-IDF (default: 5000)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set fraction (default: 0.2)",
    )

    args = parser.parse_args()

    config = TrainingConfig(
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        test_size=args.test_size,
        tfidf_config=TfidfConfig(max_features=args.max_features),
    )

    trainer = BaselineModelTrainer(config)
    X, y = trainer.load_and_prepare_data()
    trainer.train(X, y)
    trainer.save_model()

    # Demo predictions
    print("\n" + "=" * 70)
    print("DEMO: Making predictions on sample text")
    print("=" * 70)
    sample_texts = [
        "Miracle cure discovered by scientists",
        "New study confirms climate change impacts real communities",
    ]
    predictions = trainer.load_and_predict(sample_texts)
    for pred in predictions:
        print(f"\nText: {pred['text']}")
        print(f"Prediction: {pred['label']} (confidence: {pred['confidence']:.4f})")
        print(f"Probabilities: {pred['probabilities']}")


if __name__ == "__main__":
    main()
