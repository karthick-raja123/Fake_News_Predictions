"""
Ensemble Predictor: TF-IDF + DistilBERT Combination
AI Architect Implementation

Combines multiple models using weighted probability fusion:
- TF-IDF + Logistic Regression (ML baseline)
- DistilBERT (Deep Learning)
- Weighted average: 0.4 * TF-IDF + 0.6 * DistilBERT (default)

Returns:
- Final prediction (FAKE or REAL)
- Ensemble confidence score
- Individual model scores for transparency
"""

import json
import os
from typing import Dict, List, Tuple, Optional
import joblib
import numpy as np
from dataclasses import dataclass

from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
import torch


@dataclass
class PredictionResult:
    """Result of ensemble prediction"""
    text: str
    final_prediction: str  # 'FAKE' or 'REAL'
    final_confidence: float
    tfidf_prediction: str
    tfidf_prediction_idx: int
    tfidf_probability: float
    bert_prediction: str
    bert_prediction_idx: int
    bert_probability: float
    tfidf_weight: float
    bert_weight: float
    agreement: bool  # True if both models agree


class EnsemblePredictor:
    """
    Ensemble predictor combining TF-IDF and DistilBERT
    
    Architecture:
    - Model 1: TF-IDF Vectorizer + Logistic Regression
    - Model 2: DistilBERT Transformer
    
    Fusion Strategy:
    - Weighted average of probability scores
    - Configurable weights (default: 0.4 TF-IDF + 0.6 DistilBERT)
    - Returns both ensemble and individual predictions
    
    Advantages:
    - Combines shallow features (TF-IDF) with deep features (BERT)
    - More robust than single model
    - Better calibrated confidence scores
    - Fast inference due to TF-IDF baseline
    """
    
    def __init__(
        self,
        tfidf_model_path: str = "models/saved",
        bert_model_path: str = "models/saved/distilbert_fake_news_classifier.pt",
        tfidf_weight: float = 0.4,
        bert_weight: float = 0.6,
    ):
        """
        Initialize ensemble predictor
        
        Args:
            tfidf_model_path: Directory containing TF-IDF model and vectorizer
            bert_model_path: Path to DistilBERT model directory
            tfidf_weight: Weight for TF-IDF predictions (default 0.4)
            bert_weight: Weight for BERT predictions (default 0.6)
        """
        assert abs(tfidf_weight + bert_weight - 1.0) < 0.01, "Weights must sum to 1.0"
        
        self.tfidf_weight = tfidf_weight
        self.bert_weight = bert_weight
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Initializing Ensemble Predictor")
        print(f"  TF-IDF Weight: {tfidf_weight:.1%}")
        print(f"  BERT Weight:   {bert_weight:.1%}")
        print(f"  Device:        {self.device}\n")
        
        # Load TF-IDF model
        print("Loading TF-IDF model...")
        self.tfidf_vectorizer = joblib.load(
            os.path.join(tfidf_model_path, "tfidf_vectorizer.joblib")
        )
        self.tfidf_model = joblib.load(
            os.path.join(tfidf_model_path, "tfidf_logistic_regression.joblib")
        )
        print("✓ TF-IDF model loaded")
        
        # Load BERT model
        print("Loading DistilBERT model...")
        self.bert_model = DistilBertForSequenceClassification.from_pretrained(
            bert_model_path
        ).to(self.device)
        self.bert_tokenizer = DistilBertTokenizer.from_pretrained(bert_model_path)
        self.bert_model.eval()
        print("✓ DistilBERT model loaded\n")
    
    def _predict_tfidf(self, text: str) -> Tuple[int, float]:
        """
        Predict using TF-IDF + Logistic Regression
        
        Args:
            text: Input text
            
        Returns:
            prediction: 0 (FAKE) or 1 (REAL)
            probability: Probability of FAKE (class 0)
        """
        # Vectorize
        text_vec = self.tfidf_vectorizer.transform([text])
        
        # Get probability
        probabilities = self.tfidf_model.predict_proba(text_vec)[0]
        
        # Return prediction and probability of class 0 (FAKE)
        prediction = self.tfidf_model.predict(text_vec)[0]
        prob_fake = probabilities[0]
        
        return int(prediction), float(prob_fake)
    
    @torch.no_grad()
    def _predict_bert(self, text: str) -> Tuple[int, float]:
        """
        Predict using DistilBERT
        
        Args:
            text: Input text
            
        Returns:
            prediction: 0 (FAKE) or 1 (REAL)
            probability: Probability of FAKE (class 0)
        """
        # Tokenize
        encoding = self.bert_tokenizer(
            text,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        # Forward pass
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        
        outputs = self.bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(logits, dim=1)
        
        # Return prediction and probability of class 0 (FAKE)
        prediction = int(pred[0].item())
        prob_fake = float(probs[0, 0].item())
        
        return prediction, prob_fake
    
    def predict(self, text: str) -> PredictionResult:
        """
        Ensemble prediction for single text
        
        Args:
            text: Input text to classify
            
        Returns:
            PredictionResult with ensemble and individual predictions
        """
        # Get predictions from both models
        tfidf_pred, tfidf_prob = self._predict_tfidf(text)
        bert_pred, bert_prob = self._predict_bert(text)
        
        # Weighted combination of probabilities
        # Note: Both models return prob(FAKE), so we weight these directly
        ensemble_prob_fake = (
            self.tfidf_weight * tfidf_prob +
            self.bert_weight * bert_prob
        )
        
        # Final prediction: FAKE if prob > 0.5, REAL otherwise
        final_pred = 0 if ensemble_prob_fake > 0.5 else 1
        final_confidence = ensemble_prob_fake if final_pred == 0 else (1 - ensemble_prob_fake)
        
        # Check agreement
        agreement = (tfidf_pred == bert_pred)
        
        return PredictionResult(
            text=text,
            final_prediction="FAKE" if final_pred == 0 else "REAL",
            final_confidence=final_confidence,
            tfidf_prediction="FAKE" if tfidf_pred == 0 else "REAL",
            tfidf_prediction_idx=tfidf_pred,
            tfidf_probability=tfidf_prob,
            bert_prediction="FAKE" if bert_pred == 0 else "REAL",
            bert_prediction_idx=bert_pred,
            bert_probability=bert_prob,
            tfidf_weight=self.tfidf_weight,
            bert_weight=self.bert_weight,
            agreement=agreement,
        )
    
    def predict_batch(self, texts: List[str]) -> List[PredictionResult]:
        """
        Ensemble predictions for multiple texts
        
        Args:
            texts: List of input texts
            
        Returns:
            List of PredictionResult objects
        """
        results = []
        for text in texts:
            result = self.predict(text)
            results.append(result)
        return results
    
    def predict_proba(self, texts: List[str]) -> Tuple[List[int], List[float]]:
        """
        Get ensemble predictions and probabilities (for compatibility)
        
        Args:
            texts: List of input texts
            
        Returns:
            predictions: List of final predictions (0 or 1)
            probabilities: List of ensemble probabilities for FAKE class
        """
        results = self.predict_batch(texts)
        predictions = [0 if r.final_prediction == "FAKE" else 1 for r in results]
        probabilities = [r.final_confidence if r.final_prediction == "FAKE" else (1 - r.final_confidence) for r in results]
        return predictions, probabilities
    
    def set_weights(self, tfidf_weight: float, bert_weight: float):
        """
        Update model weights
        
        Args:
            tfidf_weight: New weight for TF-IDF (0.0 to 1.0)
            bert_weight: New weight for BERT (0.0 to 1.0)
        """
        assert abs(tfidf_weight + bert_weight - 1.0) < 0.01, "Weights must sum to 1.0"
        self.tfidf_weight = tfidf_weight
        self.bert_weight = bert_weight
        print(f"Updated weights: TF-IDF={tfidf_weight:.1%}, BERT={bert_weight:.1%}")


def format_prediction_result(result: PredictionResult) -> str:
    """Format prediction result for display"""
    agreement_marker = "✓" if result.agreement else "✗"
    
    output = f"""
    {'='*70}
    Text: {result.text[:60]}...
    
    ENSEMBLE PREDICTION:
      Final: {result.final_prediction:5} | Confidence: {result.final_confidence:.2%} {agreement_marker}
    
    INDIVIDUAL MODELS:
      TF-IDF:      {result.tfidf_prediction:5} | Prob(FAKE): {result.tfidf_probability:.4f} | Weight: {result.tfidf_weight:.0%}
      DistilBERT:  {result.bert_prediction:5} | Prob(FAKE): {result.bert_probability:.4f} | Weight: {result.bert_weight:.0%}
    
    CONSENSUS: {"AGREE ✓" if result.agreement else "DISAGREE ✗"}
    {'='*70}
    """
    return output


def main():
    """Example ensemble prediction"""
    
    # Initialize ensemble
    print("\n" + "="*70)
    print("ENSEMBLE PREDICTOR: TF-IDF + DistilBERT")
    print("="*70 + "\n")
    
    ensemble = EnsemblePredictor(
        tfidf_weight=0.4,
        bert_weight=0.6,
    )
    
    # Test texts
    test_texts = [
        "FDA approves new vaccine to prevent COVID-19 variants",
        "Government secretly implanting microchips in vaccines",
        "Scientists discover new antibiotic resistant to superbugs",
        "Aliens revealed to be controlling world governments",
        "New study shows climate change accelerating faster than predicted",
    ]
    
    print("\nMaking predictions...\n")
    
    results = ensemble.predict_batch(test_texts)
    
    for result in results:
        print(format_prediction_result(result))
    
    # Summary statistics
    print("\n" + "="*70)
    print("ENSEMBLE SUMMARY")
    print("="*70)
    
    agreement_count = sum(1 for r in results if r.agreement)
    
    print(f"\nTotal predictions:     {len(results)}")
    print(f"Model agreement:       {agreement_count}/{len(results)} ({100*agreement_count/len(results):.0f}%)")
    print(f"TF-IDF weight:         {ensemble.tfidf_weight:.0%}")
    print(f"DistilBERT weight:     {ensemble.bert_weight:.0%}")
    
    print("\n" + "="*70 + "\n")
    
    # Example: Changing weights
    print("TRYING DIFFERENT WEIGHTS...")
    print()
    
    ensemble.set_weights(0.6, 0.4)  # Emphasize TF-IDF
    
    test_text = test_texts[1]  # The controversial vaccine statement
    result = ensemble.predict(test_text)
    
    print(f"With TF-IDF=60%, BERT=40%:")
    print(f"  Result: {result.final_prediction} ({result.final_confidence:.2%})")
    
    ensemble.set_weights(0.2, 0.8)  # Emphasize BERT
    result = ensemble.predict(test_text)
    
    print(f"\nWith TF-IDF=20%, BERT=80%:")
    print(f"  Result: {result.final_prediction} ({result.final_confidence:.2%})")


if __name__ == "__main__":
    main()
