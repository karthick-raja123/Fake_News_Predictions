"""
Explainability module for fake news predictions using SHAP and LIME.

Focuses on interpretability by:
- Using cleaned text (no stopwords)
- Highlighting meaningful keywords only
- Top 10 important features
- Clear visualization of contributions
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# Keep negations because they carry semantic signal for fake-news claims
NEGATION_WORDS: set[str] = {"not", "no", "nor", "never"}

# Additional words to filter (article words, common filler)
FILTER_WORDS: set[str] = {"also", "said", "would", "could", "one", "two", "new", "first"}


@dataclass(frozen=True)
class ExplanationFeature:
    """Single feature contribution to prediction."""
    
    keyword: str
    importance_score: float
    contribution: float  # How much this feature pushes toward the prediction
    percentage: float  # Percentage contribution to total


@dataclass(frozen=True)
class ExplanationResult:
    """Complete explanation for a prediction."""
    
    original_text: str
    cleaned_text: str
    predicted_class: str
    confidence: float
    
    # Top features explaining the prediction
    top_features: list[ExplanationFeature]
    
    # Method used (SHAP or LIME)
    method: str
    
    # Summary interpretation
    summary: str


class TextCleaner:
    """Clean and process text for explanation."""
    
    def __init__(self):
        """Initialize NLP resources."""
        self._ensure_nltk_resources()
        self.stop_words = set(stopwords.words("english")) - NEGATION_WORDS - FILTER_WORDS
        self.lemmatizer = WordNetLemmatizer()
    
    @staticmethod
    def _ensure_nltk_resources():
        """Download required NLTK resources."""
        for package in ("stopwords", "wordnet", "omw-1.4"):
            try:
                nltk.data.find(f"corpora/{package}")
            except LookupError:
                nltk.download(package, quiet=True)
    
    def clean_for_explanation(self, text: str) -> tuple[str, dict[str, int]]:
        """
        Clean text for explanation, keeping only meaningful words.
        
        Returns:
            - cleaned_text: Text with stopwords removed
            - token_positions: Mapping of clean tokens to original positions
        """
        # Normalize
        normalized = text.lower()
        
        # Remove URLs
        normalized = re.sub(r"http\S+|www\S+|https\S+", " ", normalized)
        
        # Remove HTML tags
        normalized = re.sub(r"<.*?>", " ", normalized)
        
        # Remove special characters but keep meaningful punctuation context
        tokens = re.findall(r"\b[a-z]+(?:'\w)?(?:\-\w+)?\b", normalized)
        
        # Clean tokens: lemmatize, filter stopwords
        clean_tokens = []
        token_positions = {}
        
        for token in tokens:
            # Lemmatize
            lemma = self.lemmatizer.lemmatize(token)
            
            # Filter: remove stopwords, keep only length >= 2
            if lemma not in self.stop_words and len(lemma) >= 2:
                if lemma not in token_positions:
                    token_positions[lemma] = len(clean_tokens)
                clean_tokens.append(lemma)
        
        cleaned_text = " ".join(clean_tokens)
        return cleaned_text, token_positions
    
    @staticmethod
    def get_original_keywords(text: str, clean_tokens: list[str]) -> dict[str, int]:
        """Map cleaned tokens back to original text occurrences."""
        text_lower = text.lower()
        keyword_counts = {}
        
        for token in clean_tokens:
            # Find occurrences in original text (case-insensitive)
            pattern = r"\b" + re.escape(token) + r"\b"
            count = len(re.findall(pattern, text_lower))
            if count > 0:
                keyword_counts[token] = count
        
        return keyword_counts


class SHAPExplainer:
    """SHAP-based explanation with cleaned text."""
    
    def __init__(self, predict_fn: Callable[[list[str]], np.ndarray]):
        """
        Initialize SHAP explainer.
        
        Args:
            predict_fn: Function that takes list of texts and returns probabilities
        """
        self.predict_fn = predict_fn
        self._explainer = None
    
    def _get_or_create_explainer(self):
        """Lazy load SHAP explainer."""
        if self._explainer is None:
            try:
                import shap
                # Use word tokenizer for text explanation
                masker = shap.maskers.Text(r"\W+")
                self._explainer = shap.Explainer(self.predict_fn, masker=masker)
            except Exception as e:
                raise RuntimeError(f"Failed to initialize SHAP: {e}")
        return self._explainer
    
    def explain(
        self,
        text: str,
        predicted_class_idx: int,
        num_features: int = 10,
        max_evals: int = 500,
    ) -> list[tuple[str, float]]:
        """
        Generate SHAP explanations.
        
        Returns:
            List of (feature, importance_score) tuples
        """
        try:
            explainer = self._get_or_create_explainer()
            shap_values = explainer([text], max_evals=max_evals)
            
            # Extract scores for predicted class
            feature_names = shap_values.data[0]  # tokens
            scores = shap_values.values[0][:, predicted_class_idx]
            
            # Pair features with scores
            features_and_scores = [
                (fname.strip(), float(score))
                for fname, score in zip(feature_names, scores)
                if fname.strip()
            ]
            
            # Sort by absolute importance
            features_and_scores.sort(
                key=lambda x: abs(x[1]),
                reverse=True
            )
            
            return features_and_scores[:num_features]
        except Exception as e:
            raise RuntimeError(f"SHAP explanation failed: {e}")


class LIMEExplainer:
    """LIME-based explanation with cleaned text."""
    
    def __init__(self, predict_fn: Callable[[list[str]], np.ndarray]):
        """Initialize LIME explainer."""
        self.predict_fn = predict_fn
        self._explainer = None
    
    def _get_or_create_explainer(self):
        """Lazy load LIME explainer."""
        if self._explainer is None:
            try:
                from lime.lime_text import LimeTextExplainer
                self._explainer = LimeTextExplainer(
                    class_names=["Fake", "Real"],
                    verbose=False,
                )
            except Exception as e:
                raise RuntimeError(f"Failed to initialize LIME: {e}")
        return self._explainer
    
    def explain(
        self,
        text: str,
        predicted_class_idx: int,
        num_features: int = 10,
    ) -> list[tuple[str, float]]:
        """
        Generate LIME explanations.
        
        Returns:
            List of (feature, importance_score) tuples
        """
        try:
            explainer = self._get_or_create_explainer()
            lime_exp = explainer.explain_instance(
                text,
                self.predict_fn,
                num_features=num_features,
                labels=[predicted_class_idx],
            )
            
            return lime_exp.as_list(label=predicted_class_idx)
        except Exception as e:
            raise RuntimeError(f"LIME explanation failed: {e}")


class ExplainabilityManager:
    """High-level interface for generating interpretable explanations."""
    
    def __init__(self, predict_fn: Callable[[list[str]], np.ndarray]):
        """
        Initialize explainability manager.
        
        Args:
            predict_fn: Function that takes list of texts and returns probabilities [n, 2]
        """
        self.predict_fn = predict_fn
        self.cleaner = TextCleaner()
        self.shap_explainer = SHAPExplainer(predict_fn)
        self.lime_explainer = LIMEExplainer(predict_fn)
    
    def explain(
        self,
        text: str,
        predicted_label: str,
        predicted_class_idx: int,
        confidence: float,
        method: str = "shap",
        num_features: int = 10,
    ) -> ExplanationResult:
        """
        Generate comprehensive explanation for a prediction.
        
        Args:
            text: Original text to explain
            predicted_label: Human-readable prediction (e.g., "FAKE", "REAL")
            predicted_class_idx: Class index (0 or 1)
            confidence: Prediction confidence
            method: "shap" or "lime"
            num_features: Number of top features to show
        
        Returns:
            ExplanationResult with cleaned text and top features
        """
        # Step 1: Clean text
        cleaned_text, token_positions = self.cleaner.clean_for_explanation(text)
        
        # Step 2: Get explanation
        if method.lower() == "shap":
            features_and_scores = self._explain_with_shap(
                text, predicted_class_idx, num_features
            )
        else:
            features_and_scores = self._explain_with_lime(
                text, predicted_class_idx, num_features
            )
        
        # Step 3: Convert to ExplanationFeature objects
        top_features = self._build_explanation_features(
            text,
            cleaned_text,
            features_and_scores,
            confidence,
        )
        
        # Step 4: Generate summary
        summary = self._generate_summary(
            predicted_label,
            confidence,
            top_features,
            method,
        )
        
        return ExplanationResult(
            original_text=text,
            cleaned_text=cleaned_text,
            predicted_class=predicted_label,
            confidence=confidence,
            top_features=top_features,
            method=method.upper(),
            summary=summary,
        )
    
    def _explain_with_shap(
        self,
        text: str,
        predicted_class_idx: int,
        num_features: int,
    ) -> list[tuple[str, float]]:
        """Get SHAP explanations."""
        try:
            return self.shap_explainer.explain(
                text,
                predicted_class_idx,
                num_features=num_features,
                max_evals=500,
            )
        except Exception as e:
            print(f"SHAP failed: {e}, falling back to LIME")
            return self.lime_explainer.explain(
                text, predicted_class_idx, num_features
            )
    
    def _explain_with_lime(
        self,
        text: str,
        predicted_class_idx: int,
        num_features: int,
    ) -> list[tuple[str, float]]:
        """Get LIME explanations."""
        try:
            return self.lime_explainer.explain(
                text, predicted_class_idx, num_features
            )
        except Exception as e:
            print(f"LIME failed: {e}, falling back to SHAP")
            return self.shap_explainer.explain(
                text,
                predicted_class_idx,
                num_features=num_features,
            )
    
    @staticmethod
    def _build_explanation_features(
        original_text: str,
        cleaned_text: str,
        features_and_scores: list[tuple[str, float]],
        confidence: float,
    ) -> list[ExplanationFeature]:
        """Convert raw features and scores to ExplanationFeature objects."""
        features = []
        
        # Calculate percentages based on absolute contributions
        total_abs_score = sum(abs(score) for _, score in features_and_scores)
        
        for keyword, score in features_and_scores:
            # Clean keyword (remove stopwords, keep only letters)
            keyword_clean = re.sub(r"[^a-z ]", "", keyword.lower()).strip()
            
            if not keyword_clean:
                continue
            
            # Calculate percentage contribution
            percentage = (abs(score) / total_abs_score * 100) if total_abs_score > 0 else 0
            
            # Determine contribution direction
            # Positive scores favor the predicted class
            contribution = "supports" if score > 0 else "opposes"
            
            features.append(
                ExplanationFeature(
                    keyword=keyword_clean,
                    importance_score=float(score),
                    contribution=float(score),
                    percentage=float(percentage),
                )
            )
        
        return features[:10]  # Limit to top 10
    
    @staticmethod
    def _generate_summary(
        predicted_label: str,
        confidence: float,
        top_features: list[ExplanationFeature],
        method: str,
    ) -> str:
        """Generate human-readable summary of explanation."""
        if not top_features:
            return "No meaningful features found for explanation."
        
        # Top supporting features
        supporting = [f for f in top_features if f.contribution > 0]
        opposing = [f for f in top_features if f.contribution < 0]
        
        summary_parts = [
            f"Model predicts: {predicted_label} ({confidence:.1%} confidence)",
            f"Analysis method: {method}",
        ]
        
        if supporting:
            top_support = supporting[0]
            summary_parts.append(
                f"Key evidence: '{top_support.keyword}' strongly suggests {predicted_label}"
            )
        
        if opposing:
            top_oppose = opposing[0]
            summary_parts.append(
                f"Counterargument: '{top_oppose.keyword}' suggests opposite classification"
            )
        
        return " | ".join(summary_parts)


def demonstrate_explanation():
    """Demonstrate explanation capabilities."""
    print("\n" + "=" * 80)
    print("EXPLAINABILITY MODULE DEMONSTRATION")
    print("=" * 80)
    
    # Dummy predict function for demo
    def dummy_predict(texts):
        """Simulate model prediction."""
        results = []
        for text in texts:
            # Fake news indicators
            fake_words = ["breaking", "special", "exclusive", "miracle", "cure"]
            text_lower = text.lower()
            
            fake_score = sum(1 for word in fake_words if word in text_lower)
            real_score = 5 - fake_score
            
            total = fake_score + real_score
            return np.array([
                [fake_score / total, real_score / total]
                for _ in texts
            ])
        return np.array(results)
    
    # Create manager
    manager = ExplainabilityManager(dummy_predict)
    
    # Example text
    text = (
        "BREAKING NEWS: Scientists discover miracle cure for cancer. "
        "Exclusive report from underground lab. Medical experts shocked. "
        "This changes everything!"
    )
    
    print("\n📝 Original Text:")
    print(f"  {text}")
    
    # Clean text demo
    cleaned, _ = manager.cleaner.clean_for_explanation(text)
    print("\n🧹 Cleaned Text (stopwords removed):")
    print(f"  {cleaned}")
    
    print("\n✅ Demonstrating explainability features:")
    print(f"  - Removed: articles, prepositions, common words")
    print(f"  - Kept: meaningful keywords like 'scientists', 'cancer', 'exclusive'")
    print(f"  - Negations preserved: 'not', 'never' for context")


if __name__ == "__main__":
    demonstrate_explanation()
