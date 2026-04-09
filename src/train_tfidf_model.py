"""
TF-IDF + Logistic Regression Model Training
Fake News Classification

This script trains a classifier using TF-IDF vectorization and Logistic Regression,
then evaluates it on test data with comprehensive metrics.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "saved"


# ============================================================================
# TRAINING PIPELINE
# ============================================================================

class TfidfFakeNewsClassifier:
    """
    TF-IDF + Logistic Regression pipeline for fake news detection.
    """

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 3),
        max_features: int = 5000,
        random_state: int = 42,
    ):
        """
        Initialize classifier.

        Args:
            ngram_range: N-gram range for TF-IDF (default: (1,3))
            max_features: Maximum features for TF-IDF (default: 5000)
            random_state: Random seed for reproducibility
        """
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.random_state = random_state

        # Initialize components
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            stop_words="english",
            lowercase=True,
            min_df=2,  # Min document frequency
            max_df=0.9,  # Max document frequency
        )

        self.model = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            solver="liblinear",
            class_weight="balanced",
        )

        # Storage for training history
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load_data(
        self,
        csv_path: Path | str,
        text_column: str = "text_cleaned",
        label_column: str = "label",
    ) -> pd.DataFrame:
        """
        Load dataset from CSV.

        Args:
            csv_path: Path to CSV file
            text_column: Name of text column
            label_column: Name of label column

        Returns:
            Loaded DataFrame
        """
        csv_path = Path(csv_path)

        print(f"\n{'='*80}")
        print("LOADING DATASET")
        print(f"{'='*80}")

        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")

        df = pd.read_csv(csv_path)
        print(f"\n✓ Loaded {len(df)} records from: {csv_path.name}")

        # Check required columns
        if text_column not in df.columns:
            raise ValueError(f"Text column '{text_column}' not found")
        if label_column not in df.columns:
            raise ValueError(f"Label column '{label_column}' not found")

        # Data quality checks
        print(f"\n📊 Data Quality Checks:")
        print(f"  • Text column: {text_column}")
        print(f"  • Label column: {label_column}")
        print(f"  • Total records: {len(df)}")

        missing_text = df[text_column].isna().sum()
        missing_label = df[label_column].isna().sum()
        print(f"  • Missing text values: {missing_text}")
        print(f"  • Missing labels: {missing_label}")

        # Remove missing values
        if missing_text > 0 or missing_label > 0:
            df = df.dropna(subset=[text_column, label_column])
            print(f"  • After removing missing: {len(df)} records")

        # Class distribution
        print(f"\n📈 Class Distribution:")
        for label_val in sorted(df[label_column].unique()):
            count = (df[label_column] == label_val).sum()
            pct = (count / len(df)) * 100
            label_name = "FAKE" if label_val == 0 else "REAL"
            print(f"  • {label_name} (label={int(label_val)}): {count} ({pct:.1f}%)")

        return df

    def split_data(
        self,
        df: pd.DataFrame,
        text_column: str = "text_cleaned",
        label_column: str = "label",
        test_size: float = 0.2,
    ) -> None:
        """
        Split data into train and test sets.

        Args:
            df: Input DataFrame
            text_column: Name of text column
            label_column: Name of label column
            test_size: Test set proportion (default: 0.2)
        """
        print(f"\n{'='*80}")
        print("SPLITTING DATA")
        print(f"{'='*80}")

        X = df[text_column]
        y = df[label_column]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y,  # Maintain class balance
        )

        print(f"\n📊 Train/Test Split:")
        print(f"  • Train size: {len(self.X_train)} samples ({100 * (1 - test_size):.0f}%)")
        print(f"  • Test size: {len(self.X_test)} samples ({100 * test_size:.0f}%)")

        # Verify class distribution
        print(f"\n  Train class balance:")
        for label_val in [0, 1]:
            count = (self.y_train == label_val).sum()
            pct = (count / len(self.y_train)) * 100
            label_name = "FAKE" if label_val == 0 else "REAL"
            print(f"    • {label_name}: {count} ({pct:.1f}%)")

        print(f"\n  Test class balance:")
        for label_val in [0, 1]:
            count = (self.y_test == label_val).sum()
            pct = (count / len(self.y_test)) * 100
            label_name = "FAKE" if label_val == 0 else "REAL"
            print(f"    • {label_name}: {count} ({pct:.1f}%)")

    def vectorize_data(self) -> None:
        """Apply TF-IDF vectorization."""
        print(f"\n{'='*80}")
        print("VECTORIZING DATA (TF-IDF)")
        print(f"{'='*80}")

        print(f"\n🔧 TF-IDF Configuration:")
        print(f"  • N-gram range: {self.ngram_range}")
        print(f"  • Max features: {self.max_features}")
        print(f"  • Stop words: English")
        print(f"  • Min document frequency: 2")
        print(f"  • Max document frequency: 0.9")

        print(f"\n📊 Vectorizing...")
        self.X_train = self.vectorizer.fit_transform(self.X_train)
        self.X_test = self.vectorizer.transform(self.X_test)

        print(f"\n✓ Vectorization complete:")
        print(f"  • Train shape: {self.X_train.shape}")
        print(f"  • Test shape: {self.X_test.shape}")
        print(f"  • Features created: {self.X_train.shape[1]}")

        # Top features
        feature_names = self.vectorizer.get_feature_names_out()
        print(f"\n  Top 10 features by index:")
        for idx in range(min(10, len(feature_names))):
            print(f"    • {feature_names[idx]}")

    def train(self) -> dict:
        """
        Train Logistic Regression model.

        Returns:
            Training statistics
        """
        print(f"\n{'='*80}")
        print("TRAINING LOGISTIC REGRESSION")
        print(f"{'='*80}")

        print(f"\n🤖 Model Configuration:")
        print(f"  • Algorithm: Logistic Regression")
        print(f"  • Max iterations: 1000")
        print(f"  • Solver: liblinear")
        print(f"  • Class weight: balanced")
        print(f"  • Random state: {self.random_state}")

        print(f"\n📊 Training on {len(self.y_train)} samples...")
        self.model.fit(self.X_train, self.y_train)
        print(f"✓ Training complete")

        # Get coefficients
        coefficients = self.model.coef_[0]
        intercept = self.model.intercept_[0]

        print(f"\n📈 Model Parameters:")
        print(f"  • Intercept: {intercept:.4f}")
        print(f"  • Coefficients: {len(coefficients)} features")
        print(f"  • Max coefficient: {np.max(np.abs(coefficients)):.4f}")

        return {
            "coefficients": coefficients,
            "intercept": intercept,
            "n_features": len(coefficients),
        }

    def evaluate(self) -> dict:
        """
        Evaluate model on test set.

        Returns:
            Evaluation metrics
        """
        print(f"\n{'='*80}")
        print("MODEL EVALUATION")
        print(f"{'='*80}")

        # Predictions
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]

        # Metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, zero_division=0)
        recall = recall_score(self.y_test, y_pred, zero_division=0)
        f1 = f1_score(self.y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)

        print(f"\n📊 Performance Metrics:")
        print(f"  • Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  • Precision: {precision:.4f} ({precision*100:.2f}%)")
        print(f"  • Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"  • F1-Score:  {f1:.4f}")
        print(f"  • ROC-AUC:   {roc_auc:.4f}")

        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        print(f"\n🔍 Confusion Matrix Analysis:")
        print(f"  • True Negatives (correct REAL): {tn}")
        print(f"  • False Positives (claimed FAKE but REAL): {fp}")
        print(f"  • False Negatives (claimed REAL but FAKE): {fn}")
        print(f"  • True Positives (correct FAKE): {tp}")

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0

        print(f"\n  • Specificity (correct REAL detection): {specificity:.4f}")
        print(f"  • Sensitivity (correct FAKE detection): {sensitivity:.4f}")

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "confusion_matrix": cm,
            "y_pred": y_pred,
            "y_pred_proba": y_pred_proba,
            "specificity": specificity,
            "sensitivity": sensitivity,
        }

    def save_model(self, model_path: Path | str | None = None) -> Path:
        """
        Save model and vectorizer using joblib.

        Args:
            model_path: Path to save model (optional)

        Returns:
            Path where model was saved
        """
        print(f"\n{'='*80}")
        print("SAVING MODEL")
        print(f"{'='*80}")

        if model_path is None:
            model_path = MODELS_DIR / "tfidf_logistic_regression.joblib"

        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        # Save model
        joblib.dump(self.model, model_path)
        print(f"\n✓ Model saved: {model_path}")

        # Save vectorizer
        vectorizer_path = model_path.parent / "tfidf_vectorizer.joblib"
        joblib.dump(self.vectorizer, vectorizer_path)
        print(f"✓ Vectorizer saved: {vectorizer_path}")

        # Save metadata
        metadata = {
            "ngram_range": self.ngram_range,
            "max_features": self.max_features,
            "n_features_created": self.X_train.shape[1],
            "model_type": "LogisticRegression",
            "vectorizer_type": "TfidfVectorizer",
        }

        metadata_path = model_path.parent / "model_metadata.joblib"
        joblib.dump(metadata, metadata_path)
        print(f"✓ Metadata saved: {metadata_path}")

        return model_path


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main training pipeline."""

    # Initialize classifier
    classifier = TfidfFakeNewsClassifier(
        ngram_range=(1, 3),
        max_features=5000,
    )

    # Load data
    csv_path = DATA_DIR / "merged_fake_news_demo_preprocessed.csv"
    df = classifier.load_data(csv_path, text_column="text_cleaned")

    # Split data
    classifier.split_data(df, text_column="text_cleaned")

    # Vectorize
    classifier.vectorize_data()

    # Train
    training_stats = classifier.train()

    # Evaluate
    eval_metrics = classifier.evaluate()

    # Save model
    model_path = classifier.save_model()

    # Summary
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE!")
    print(f"{'='*80}")
    print(f"""
✅ Model successfully trained and saved

📊 Final Metrics:
   • Accuracy:  {eval_metrics['accuracy']:.4f}
   • Precision: {eval_metrics['precision']:.4f}
   • Recall:    {eval_metrics['recall']:.4f}
   • F1-Score:  {eval_metrics['f1']:.4f}
   • ROC-AUC:   {eval_metrics['roc_auc']:.4f}

📁 Saved Files:
   • Model: {model_path}
   • Vectorizer: {model_path.parent / 'tfidf_vectorizer.joblib'}
   • Metadata: {model_path.parent / 'model_metadata.joblib'}

Next Steps:
   1. Review QA evaluation: python src/qa_evaluate_model.py
   2. Test on new data: python src/predict.py "your text"
   3. Check feature importance: python src/explain_model.py
""")


if __name__ == "__main__":
    main()
