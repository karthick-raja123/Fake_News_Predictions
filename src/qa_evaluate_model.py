"""
QA Model Evaluation - Fake News Classifier
Comprehensive analysis including confusion matrix, classification report,
and detailed error analysis.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "saved"


# ============================================================================
# QA EVALUATION
# ============================================================================

class ModelQAEvaluator:
    """
    Comprehensive QA evaluation for fake news classifier.
    """

    def __init__(self, model_path: Path | str | None = None):
        """
        Initialize evaluator and load model.

        Args:
            model_path: Path to saved model (optional)
        """
        self.model_path = (
            Path(model_path)
            if model_path
            else MODELS_DIR / "tfidf_logistic_regression.joblib"
        )
        self.vectorizer_path = (
            self.model_path.parent / "tfidf_vectorizer.joblib"
        )

        # Load model and vectorizer
        self.load_artifacts()

        # Storage for evaluation data
        self.X_test = None
        self.y_test = None
        self.y_pred = None
        self.y_pred_proba = None
        self.test_texts = None

    def load_artifacts(self) -> None:
        """Load model, vectorizer, and metadata."""
        print(f"\n{'='*80}")
        print("LOADING MODEL ARTIFACTS")
        print(f"{'='*80}")

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.model = joblib.load(self.model_path)
        print(f"\n✓ Model loaded: {self.model_path.name}")

        self.vectorizer = joblib.load(self.vectorizer_path)
        print(f"✓ Vectorizer loaded: {self.vectorizer_path.name}")

        metadata_path = self.model_path.parent / "model_metadata.joblib"
        if metadata_path.exists():
            self.metadata = joblib.load(metadata_path)
            print(f"✓ Metadata loaded: {metadata_path.name}")
        else:
            self.metadata = {}

    def prepare_test_data(
        self,
        csv_path: Path | str = None,
        text_column: str = "text_cleaned",
        label_column: str = "label",
    ) -> None:
        """
        Prepare test data from dataset.

        Args:
            csv_path: Path to CSV file
            text_column: Name of text column
            label_column: Name of label column
        """
        print(f"\n{'='*80}")
        print("PREPARING TEST DATA")
        print(f"{'='*80}")

        if csv_path is None:
            csv_path = DATA_DIR / "merged_fake_news_demo_preprocessed.csv"

        csv_path = Path(csv_path)

        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")

        df = pd.read_csv(csv_path)
        df = df.dropna(subset=[text_column, label_column])

        print(f"\n✓ Loaded {len(df)} records")

        # Split like training
        X = df[text_column]
        y = df[label_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.X_test = self.vectorizer.transform(X_test)
        self.y_test = y_test.values
        self.test_texts = X_test.values

        print(f"✓ Test set: {len(self.y_test)} samples")
        print(f"✓ Vectorized shape: {self.X_test.shape}")

    def generate_predictions(self) -> None:
        """Generate predictions on test set."""
        print(f"\n{'='*80}")
        print("GENERATING PREDICTIONS")
        print(f"{'='*80}")

        self.y_pred = self.model.predict(self.X_test)
        self.y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]

        print(f"\n✓ Predictions generated for {len(self.y_test)} samples")

    def confusion_matrix_analysis(self) -> dict:
        """
        Analyze confusion matrix in detail.

        Returns:
            Confusion matrix breakdown
        """
        print(f"\n{'='*80}")
        print("CONFUSION MATRIX ANALYSIS")
        print(f"{'='*80}")

        cm = confusion_matrix(self.y_test, self.y_pred)
        tn, fp, fn, tp = cm.ravel()

        total = len(self.y_test)

        print(f"\n🔍 Confusion Matrix:")
        print(f"""
        ┌─────────────────────────┬─────────────────────────┐
        │   PREDICTED             │        ACTUAL           │
        ├─────────────────┬───────┼──────────────┬──────────┤
        │                 │ FAKE  │  REAL (Neg)  │ FAKE (Pos)
        ├─────────────────┼───────┼──────────────┼──────────┤
        │ REAL (Predicted)│  TN   │      {tn:>6}  │   FP  {fp:>5} │
        │ FAKE (Predicted)│  FN   │      {fn:>6}  │   TP  {tp:>5} │
        └─────────────────┴───────┴──────────────┴──────────┘

Legend:
  • TN (True Negatives):  Model correctly predicted REAL as REAL
  • FP (False Positives): Model incorrectly predicted FAKE as REAL  ⚠️ False alarm
  • FN (False Negatives): Model incorrectly predicted REAL as FAKE  ⚠️ Missed fake
  • TP (True Positives):  Model correctly predicted FAKE as FAKE
""")

        # Rates
        print(f"📊 Key Statistics:")

        if tn + fp > 0:
            specificity = tn / (tn + fp)
            print(f"  • Specificity (Real detection rate): {specificity:.4f} ({specificity*100:.2f}%)")
        else:
            specificity = 0
            print(f"  • Specificity: N/A (no actual negatives)")

        if tp + fn > 0:
            sensitivity = tp / (tp + fn)
            print(f"  • Sensitivity (Fake detection rate): {sensitivity:.4f} ({sensitivity*100:.2f}%)")
        else:
            sensitivity = 0
            print(f"  • Sensitivity: N/A (no actual positives)")

        if tp + fp > 0:
            precision = tp / (tp + fp)
            print(f"  • Precision (of FAKE predictions): {precision:.4f} ({precision*100:.2f}%)")
        else:
            precision = 0
            print(f"  • Precision: N/A (no FAKE predictions)")

        accuracy = (tp + tn) / total
        print(f"  • Accuracy (Overall correct): {accuracy:.4f} ({accuracy*100:.2f}%)")

        # Error rates
        false_positive_rate = fp / (tn + fp) if (tn + fp) > 0 else 0
        false_negative_rate = fn / (tp + fn) if (tp + fn) > 0 else 0

        print(f"\n⚠️  Error Rates:")
        print(f"  • False Positive Rate: {false_positive_rate:.4f} ({false_positive_rate*100:.2f}%)")
        print(f"    → {fp} real news incorrectly flagged as fake")
        print(f"  • False Negative Rate: {false_negative_rate:.4f} ({false_negative_rate*100:.2f}%)")
        print(f"    → {fn} fake news incorrectly classified as real")

        return {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "specificity": specificity,
            "sensitivity": sensitivity,
            "precision": precision,
            "accuracy": accuracy,
            "false_positive_rate": false_positive_rate,
            "false_negative_rate": false_negative_rate,
        }

    def classification_report_analysis(self) -> str:
        """
        Generate detailed classification report.

        Returns:
            Classification report string
        """
        print(f"\n{'='*80}")
        print("CLASSIFICATION REPORT")
        print(f"{'='*80}\n")

        report = classification_report(
            self.y_test,
            self.y_pred,
            target_names=["FAKE (0)", "REAL (1)"],
            digits=4,
        )

        print(report)
        return report

    def error_analysis(self) -> dict:
        """
        Detailed analysis of false positives and false negatives.

        Returns:
            Error analysis dictionary
        """
        print(f"\n{'='*80}")
        print("ERROR ANALYSIS")
        print(f"{'='*80}")

        # False positives (predicted FAKE, actually REAL)
        fp_mask = (self.y_pred == 0) & (self.y_test == 1)
        fp_indices = np.where(fp_mask)[0]
        fp_texts = self.test_texts[fp_indices]
        fp_probs = self.y_pred_proba[fp_indices]

        print(f"\n🔴 FALSE POSITIVES (Model said FAKE, but REAL)")
        print(f"   Total: {len(fp_texts)}")
        if len(fp_texts) > 0:
            print(f"   Avg confidence: {np.mean(1 - fp_probs):.4f}")
            print(f"\n   Sample False Positives:")
            for idx, (text, prob) in enumerate(zip(fp_texts[:3], fp_probs[:3])):
                if len(text) > 100:
                    text = text[:100] + "..."
                print(f"   {idx + 1}. CONFIDENCE: {1 - prob:.4f}")
                print(f"      TEXT: {text}\n")

        # False negatives (predicted REAL, actually FAKE)
        fn_mask = (self.y_pred == 1) & (self.y_test == 0)
        fn_indices = np.where(fn_mask)[0]
        fn_texts = self.test_texts[fn_indices]
        fn_probs = self.y_pred_proba[fn_indices]

        print(f"\n🟠 FALSE NEGATIVES (Model said REAL, but FAKE)")
        print(f"   Total: {len(fn_texts)}")
        if len(fn_texts) > 0:
            print(f"   Avg confidence: {np.mean(fn_probs):.4f}")
            print(f"\n   Sample False Negatives:")
            for idx, (text, prob) in enumerate(zip(fn_texts[:3], fn_probs[:3])):
                if len(text) > 100:
                    text = text[:100] + "..."
                print(f"   {idx + 1}. CONFIDENCE: {prob:.4f}")
                print(f"      TEXT: {text}\n")

        # True positives
        tp_mask = (self.y_pred == 0) & (self.y_test == 0)
        tp_indices = np.where(tp_mask)[0]
        tp_texts = self.test_texts[tp_indices]
        tp_probs = self.y_pred_proba[tp_indices]

        print(f"\n🟢 TRUE POSITIVES (Model correctly said FAKE)")
        print(f"   Total: {len(tp_texts)}")
        if len(tp_texts) > 0:
            print(f"   Avg confidence: {np.mean(1 - tp_probs):.4f}")

        # True negatives
        tn_mask = (self.y_pred == 1) & (self.y_test == 1)
        tn_indices = np.where(tn_mask)[0]
        tn_texts = self.test_texts[tn_indices]
        tn_probs = self.y_pred_proba[tn_indices]

        print(f"\n🔵 TRUE NEGATIVES (Model correctly said REAL)")
        print(f"   Total: {len(tn_texts)}")
        if len(tn_texts) > 0:
            print(f"   Avg confidence: {np.mean(tn_probs):.4f}")

        return {
            "false_positives": {
                "count": len(fp_texts),
                "texts": fp_texts,
                "confidences": fp_probs,
            },
            "false_negatives": {
                "count": len(fn_texts),
                "texts": fn_texts,
                "confidences": fn_probs,
            },
            "true_positives": {
                "count": len(tp_texts),
                "texts": tp_texts,
                "confidences": tp_probs,
            },
            "true_negatives": {
                "count": len(tn_texts),
                "texts": tn_texts,
                "confidences": tn_probs,
            },
        }

    def roc_analysis(self) -> dict:
        """
        ROC curve analysis.

        Returns:
            ROC analysis results
        """
        print(f"\n{'='*80}")
        print("ROC CURVE ANALYSIS")
        print(f"{'='*80}")

        fpr, tpr, thresholds = roc_curve(self.y_test, self.y_pred_proba)
        roc_auc = auc(fpr, tpr)

        print(f"\n📊 ROC-AUC Score: {roc_auc:.4f}")
        print(f"""
ROC-AUC Interpretation:
  • 0.5:  Random classifier (no discriminative power)
  • 0.7:  Acceptable classifier
  • 0.8:  Good classifier
  • 0.9:  Excellent classifier
  • 1.0:  Perfect classifier

Your model: {roc_auc:.4f} - """, end="")

        if roc_auc >= 0.9:
            print("Excellent!")
        elif roc_auc >= 0.8:
            print("Good!")
        elif roc_auc >= 0.7:
            print("Acceptable")
        else:
            print("Needs improvement")

        return {
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
            "auc": roc_auc,
        }

    def threshold_analysis(self) -> None:
        """Analyze different classification thresholds."""
        print(f"\n{'='*80}")
        print("THRESHOLD ANALYSIS")
        print(f"{'='*80}\n")

        print("How threshold affects predictions:")
        print("(Lower threshold → More FAKE predictions → Higher recall, lower precision)")
        print("(Higher threshold → Fewer FAKE predictions → Lower recall, higher precision)\n")

        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

        for thresh in thresholds:
            y_pred_thresh = (self.y_pred_proba > thresh).astype(int)

            # Recalculate metrics
            from sklearn.metrics import precision_score, recall_score, f1_score

            precision = precision_score(
                self.y_test, y_pred_thresh, zero_division=0
            )
            recall = recall_score(self.y_test, y_pred_thresh, zero_division=0)
            f1 = f1_score(self.y_test, y_pred_thresh, zero_division=0)

            # Count predictions
            n_fake = np.sum(y_pred_thresh == 0)
            n_real = np.sum(y_pred_thresh == 1)

            print(f"Threshold: {thresh}")
            print(f"  Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
            print(f"  Predictions: {n_fake} FAKE, {n_real} REAL")
            print()

    def generate_report(self) -> None:
        """Generate complete QA report."""
        print(f"\n\n{'='*80}")
        print("QA EVALUATION - SUMMARY REPORT")
        print(f"{'='*80}\n")

        # Run all analyses
        cm_analysis = self.confusion_matrix_analysis()
        self.classification_report_analysis()
        error_analysis = self.error_analysis()
        roc_analysis = self.roc_analysis()
        self.threshold_analysis()

        # Final summary
        print(f"\n{'='*80}")
        print("KEY FINDINGS")
        print(f"{'='*80}\n")

        print("✅ STRENGTHS:")
        if cm_analysis["specificity"] > 0.7:
            print(f"  • Good at detecting REAL news (Specificity: {cm_analysis['specificity']:.4f})")
        if cm_analysis["sensitivity"] > 0.6:
            print(f"  • Good at detecting FAKE news (Sensitivity: {cm_analysis['sensitivity']:.4f})")
        if roc_analysis["auc"] > 0.7:
            print(f"  • Strong discriminative power (ROC-AUC: {roc_analysis['auc']:.4f})")

        print("\n⚠️  WEAKNESSES:")
        if cm_analysis["false_positive_rate"] > 0.2:
            print(f"  • High false positive rate ({cm_analysis['false_positive_rate']:.4f})")
            print(f"    → Flagging real news as fake too often ({error_analysis['false_positives']['count']} cases)")
        if cm_analysis["false_negative_rate"] > 0.3:
            print(f"  • High false negative rate ({cm_analysis['false_negative_rate']:.4f})")
            print(f"    → Missing actual fake news ({error_analysis['false_negatives']['count']} cases)")

        print("\n💡 RECOMMENDATIONS:")
        print("  1. For higher precision (fewer false alarms):")
        print("     → Increase prediction threshold from 0.5 to 0.6-0.7")
        print("  2. For higher recall (catch more fakes):")
        print("     → Decrease prediction threshold from 0.5 to 0.3-0.4")
        print("  3. For better overall performance:")
        print("     → Collect larger training dataset (current: 30 samples)")
        print("     → Add more diverse fake news examples")
        print("     → Use larger pre-trained models (BERT, RoBERTa)")

        print("\n✅ EVALUATION COMPLETE\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main QA evaluation."""
    evaluator = ModelQAEvaluator()

    # Prepare test data
    evaluator.prepare_test_data()

    # Generate predictions
    evaluator.generate_predictions()

    # Generate report
    evaluator.generate_report()


if __name__ == "__main__":
    main()
