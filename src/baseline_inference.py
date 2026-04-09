"""
Production inference API for TF-IDF + Logistic Regression fake news classifier.

Usage:
    from src.baseline_inference import BaselineInference
    
    inference = BaselineInference()
    result = inference.predict("Sample fake news text here")
    print(result)  # {'label': 'Fake', 'confidence': 0.92, 'probabilities': {...}}
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from src.preprocessing import clean_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "saved" / "baseline" / "model.joblib"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "models" / "saved" / "baseline" / "config.json"


class BaselineInference:
    """
    Production-ready inference using TF-IDF + Logistic Regression.

    Attributes:
        pipeline: Loaded sklearn Pipeline with fitted TfidfVectorizer + LogisticRegression
        config: Model configuration with hyperparameters and labels
    """

    def __init__(
        self, model_path: Path = DEFAULT_MODEL_PATH, config_path: Path = DEFAULT_CONFIG_PATH
    ):
        """
        Initialize inference by loading saved model and configuration.

        Args:
            model_path: Path to model.joblib (serialized Pipeline)
            config_path: Path to config.json with hyperparameters

        Raises:
            FileNotFoundError: If model or config files don't exist
            ValueError: If config doesn't contain required fields
        """
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")

        # Load pipeline (TfidfVectorizer + LogisticRegression)
        self.pipeline = joblib.load(model_path)

        # Load configuration
        with open(config_path) as f:
            self.config = json.load(f)

        if "labels" not in self.config:
            raise ValueError("Config must contain 'labels' field")

        self.labels = {int(k): v for k, v in self.config["labels"].items()}

    def predict(self, text: str) -> dict:
        """
        Predict if text is fake or real news.

        Args:
            text: Raw news text to classify

        Returns:
            Dictionary with:
            - label: "Fake" or "Real"
            - confidence: Probability of predicted class (0-1)
            - probabilities: Dict with fake/real probabilities
            - metadata: Number of features used
        """
        # Clean text
        cleaned_text = clean_text(text)

        # Get prediction and probabilities
        pred_class = self.pipeline.predict([cleaned_text])[0]
        pred_proba = self.pipeline.predict_proba([cleaned_text])[0]

        return {
            "label": self.labels[pred_class],
            "confidence": float(max(pred_proba)),
            "probabilities": {
                "fake": float(pred_proba[0]),
                "real": float(pred_proba[1]),
            },
            "metadata": {
                "model": "TF-IDF + Logistic Regression",
                "tfidf_features": self.config["tfidf"]["max_features"],
                "ngram_range": self.config["tfidf"]["ngram_range"],
            },
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """
        Predict for multiple texts efficiently.

        Args:
            texts: List of news texts

        Returns:
            List of prediction dictionaries
        """
        return [self.predict(text) for text in texts]

    def get_feature_names(self) -> list[str]:
        """Get TF-IDF feature names (vocabulary)."""
        return self.pipeline.named_steps["tfidf"].get_feature_names_out().tolist()

    def get_top_features(self, n: int = 10) -> list[tuple[str, float]]:
        """
        Get top features by absolute coefficient weight from Logistic Regression.

        Args:
            n: Number of top features to return

        Returns:
            List of (feature_name, coefficient) tuples sorted by absolute weight
        """
        vectorizer = self.pipeline.named_steps["tfidf"]
        classifier = self.pipeline.named_steps["lr"]

        feature_names = vectorizer.get_feature_names_out()
        coefficients = classifier.coef_[0]

        # Sort by absolute value
        top_indices = sorted(range(len(coefficients)), key=lambda i: abs(coefficients[i]), reverse=True)[:n]

        return [(feature_names[i], float(coefficients[i])) for i in top_indices]


if __name__ == "__main__":
    # Demo
    inference = BaselineInference()

    print("=" * 70)
    print("BASELINE INFERENCE DEMO")
    print("=" * 70)

    test_samples = [
        "Breaking: Scientists discover miracle cure for disease",
        "New climate study confirms warming trends in last decade",
        "Celebrity caught doing shocking thing (you won't believe it!)",
    ]

    for text in test_samples:
        print(f"\nText: {text[:60]}...")
        result = inference.predict(text)
        print(f"  Prediction: {result['label']} (confidence: {result['confidence']:.4f})")
        print(f"  Probabilities: {result['probabilities']}")

    print("\n" + "=" * 70)
    print("TOP DISCRIMINATIVE FEATURES")
    print("=" * 70)
    top_features = inference.get_top_features(10)
    for feature, coef in top_features:
        direction = "→ Real" if coef > 0 else "→ Fake"
        print(f"  {feature:20s} {coef:+.4f}  {direction}")
