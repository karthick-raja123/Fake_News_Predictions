"""
Integrated Ensemble with Rules + Explainability
AI Architect + Senior Engineer + XAI Expert

Complete pipeline combining:
1. TF-IDF + DistilBERT ensemble (core predictions)
2. Rule-based detection (heuristic layer, max 30% influence)
3. SHAP/LIME explanations (interpretability)

Returns: Prediction + Confidence + Explanation + Triggered Rules
"""

import os
import json
from typing import Dict, List, Optional, Tuple
from dataclasses import asdict
import joblib
import torch

from src.rule_based_detector import (
    RuleBasedFakeNewsDetector,
    integrate_rules_into_ensemble,
)
from src.explainer import TFIDFExplainer, BertExplainer, Explanation


class IntegratedEnsemblePredictor:
    """
    Production ensemble combining ML models, rules, and explanations
    
    Architecture:
    ┌─────────────────────────────────────────┐
    │         Input Text                      │
    ├─────────────────────────────────────────┤
    │ LAYER 1: ML Models                      │
    │  - TF-IDF + Logistic Regression (40%)   │
    │  - DistilBERT Transformer (60%)         │
    │  → Ensemble Probability                 │
    ├─────────────────────────────────────────┤
    │ LAYER 2: Rule-Based Detection           │
    │  - Triggers on confidence < 0.6         │
    │  - Max influence: 30%                   │
    │  → Adjust probability if confident      │
    ├─────────────────────────────────────────┤
    │ LAYER 3: Explainability (Optional)      │
    │  - SHAP/LIME: Top 10 important words    │
    │  - Rule explanations                    │
    │  → Human-interpretable explanation      │
    └─────────────────────────────────────────┘
    
    Output:
    - Final prediction (FAKE/REAL)
    - Confidence score (0-1)
    - Top 10 important features
    - Triggered rules
    - Full explanation
    """
    
    def __init__(
        self,
        tfidf_model_path: str = "models/saved",
        bert_model_path: str = "models/saved/distilbert_fake_news_classifier.pt",
        tfidf_weight: float = 0.4,
        bert_weight: float = 0.6,
        rule_max_influence: float = 0.30,
        enable_explainability: bool = True,
    ):
        """
        Initialize integrated ensemble
        
        Args:
            tfidf_model_path: Path to TF-IDF models
            bert_model_path: Path to BERT model
            tfidf_weight: Weight for TF-IDF (default 0.4)
            bert_weight: Weight for BERT (default 0.6)
            rule_max_influence: Max rule influence (default 0.30 = 30%)
            enable_explainability: Generate explanations (slower)
        """
        assert abs(tfidf_weight + bert_weight - 1.0) < 0.01, "Weights must sum to 1"
        
        self.tfidf_weight = tfidf_weight
        self.bert_weight = bert_weight
        self.rule_max_influence = rule_max_influence
        self.enable_explainability = enable_explainability
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print("Initializing Integrated Ensemble Predictor")
        print(f"  TF-IDF Weight:     {tfidf_weight:.0%}")
        print(f"  BERT Weight:       {bert_weight:.0%}")
        print(f"  Rule Influence:    {rule_max_influence:.0%}")
        print(f"  Explainability:    {'ON' if enable_explainability else 'OFF'}")
        print()
        
        # Load TF-IDF components
        print("Loading TF-IDF model...")
        self.tfidf_vectorizer = joblib.load(
            os.path.join(tfidf_model_path, "tfidf_vectorizer.joblib")
        )
        self.tfidf_model = joblib.load(
            os.path.join(tfidf_model_path, "tfidf_logistic_regression.joblib")
        )
        
        # Load BERT components
        print("Loading DistilBERT model...")
        from transformers import (
            DistilBertForSequenceClassification,
            DistilBertTokenizer,
        )
        self.bert_model = DistilBertForSequenceClassification.from_pretrained(
            bert_model_path
        ).to(self.device)
        self.bert_tokenizer = DistilBertTokenizer.from_pretrained(bert_model_path)
        self.bert_model.eval()
        
        # Initialize rule-based detector
        print("Loading rule-based detector...")
        self.rule_detector = RuleBasedFakeNewsDetector()
        
        # Initialize explainers
        if enable_explainability:
            print("Loading explainers...")
            self.tfidf_explainer = TFIDFExplainer(self.tfidf_vectorizer, self.tfidf_model)
            self.bert_explainer = BertExplainer(self.bert_model, self.bert_tokenizer)
        
        print("✓ Ensemble loaded successfully\n")
    
    def _predict_tfidf(self, text: str) -> Tuple[int, float]:
        """Get TF-IDF prediction (0=FAKE, 1=REAL) and probability"""
        text_vec = self.tfidf_vectorizer.transform([text])
        probabilities = self.tfidf_model.predict_proba(text_vec)[0]
        prediction = self.tfidf_model.predict(text_vec)[0]
        prob_fake = probabilities[0]  # Probability of FAKE (class 0)
        return int(prediction), float(prob_fake)
    
    @torch.no_grad()
    def _predict_bert(self, text: str) -> Tuple[int, float]:
        """Get BERT prediction (0=FAKE, 1=REAL) and probability"""
        encoding = self.bert_tokenizer(
            text,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        
        outputs = self.bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(logits, dim=1)
        
        prediction = int(pred[0].item())
        prob_fake = float(probs[0, 0].item())  # Probability of FAKE (class 0)
        
        return prediction, prob_fake
    
    def predict(self, text: str) -> Dict:
        """
        Complete prediction with all layers
        
        Args:
            text: Input text to classify
            
        Returns:
            Dictionary with:
            - final_prediction: "FAKE" or "REAL"
            - final_confidence: 0-1
            - ensemble_prediction: Before rule adjustment
            - ensemble_confidence: Before rule adjustment
            - rules_applied: Whether rules were applied
            - top_features: List of (word, importance) tuples
            - explanation: Human-readable summary
        """
        
        # LAYER 1: Ensemble predictions
        tfidf_pred, tfidf_prob = self._predict_tfidf(text)
        bert_pred, bert_prob = self._predict_bert(text)
        
        # Blend probabilities
        ensemble_prob_fake = (
            self.tfidf_weight * tfidf_prob +
            self.bert_weight * bert_prob
        )
        
        # Make initial decision
        ensemble_pred = 0 if ensemble_prob_fake > 0.5 else 1
        ensemble_conf = ensemble_prob_fake if ensemble_pred == 0 else (1 - ensemble_prob_fake)
        
        # LAYER 2: Rule-based adjustment
        rule_result = self.rule_detector.detect(text)
        
        final_pred, final_prob, final_conf = integrate_rules_into_ensemble(
            ensemble_pred,
            ensemble_prob_fake,
            ensemble_conf,
            rule_result,
            rule_max_influence=self.rule_max_influence,
        )
        
        rules_applied = final_conf != ensemble_conf
        
        # LAYER 3: Explainability
        top_features = []
        explanation_text = ""
        
        if self.enable_explainability:
            try:
                # Get explanations from both models
                tfidf_expl = self.tfidf_explainer.explain(text, top_n=10)
                bert_expl = self.bert_explainer.explain(text, top_n=10)
                
                # Combine (take from both, deduplicate)
                combined_features = {}
                for feat, imp in tfidf_expl.top_features:
                    combined_features[feat] = imp
                for feat, imp in bert_expl.top_features:
                    if feat in combined_features:
                        combined_features[feat] = (combined_features[feat] + imp) / 2
                    else:
                        combined_features[feat] = imp
                
                # Sort and get top 10
                sorted_features = sorted(
                    combined_features.items(),
                    key=lambda x: x[1],
                    reverse=True,
                )
                top_features = sorted_features[:10]
                
                # Build explanation
                pred_label = "FAKE" if final_pred == 0 else "REAL"
                explanation_text = (
                    f"Prediction: {pred_label} ({final_conf:.0%} confident). "
                )
                
                if rules_applied and len(rule_result.triggered_rules) > 0:
                    explanation_text += (
                        f"Rules detected: {', '.join(rule_result.triggered_rules[:2])}. "
                    )
                
                top_words = [f for f, _ in top_features[:3]]
                explanation_text += f"Top indicators: {', '.join(top_words)}."
                
            except Exception as e:
                explanation_text = f"Prediction: {'FAKE' if final_pred == 0 else 'REAL'} ({final_conf:.0%})"
        
        return {
            "text": text[:100],
            "final_prediction": "FAKE" if final_pred == 0 else "REAL",
            "final_confidence": final_conf,
            "tfidf_prediction": "FAKE" if tfidf_pred == 0 else "REAL",
            "tfidf_probability": tfidf_prob,
            "bert_prediction": "FAKE" if bert_pred == 0 else "REAL",
            "bert_probability": bert_prob,
            "ensemble_prediction": "FAKE" if ensemble_pred == 0 else "REAL",
            "ensemble_confidence": ensemble_conf,
            "rules_applied": rules_applied,
            "triggered_rules": rule_result.triggered_rules[:3],
            "top_features": top_features,
            "explanation": explanation_text,
            "tfidf_weight": self.tfidf_weight,
            "bert_weight": self.bert_weight,
        }
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict on multiple texts"""
        return [self.predict(text) for text in texts]


def format_prediction_output(result: Dict, width: int = 80) -> str:
    """Format prediction for display"""
    output = f"""
    {'='*width}
    INTEGRATED ENSEMBLE PREDICTION
    {'='*width}
    
    TEXT: {result['text']}...
    
    {'─'*width}
    FINAL DECISION
    {'─'*width}
    Prediction:     {result['final_prediction']}
    Confidence:     {result['final_confidence']:.0%}
    
    {'─'*width}
    INDIVIDUAL MODELS
    {'─'*width}
    TF-IDF:      {result['tfidf_prediction']:5} (prob={result['tfidf_probability']:.3f})  [{result['tfidf_weight']:.0%}]
    DistilBERT:  {result['bert_prediction']:5} (prob={result['bert_probability']:.3f})  [{result['bert_weight']:.0%}]
    ─ Ensemble:  {result['ensemble_prediction']:5} (conf={result['ensemble_confidence']:.3f})
    """
    
    if result['rules_applied']:
        output += f"""
    {'─'*width}
    RULE-BASED ADJUSTMENT (Applied)
    {'─'*width}"""
        for rule in result['triggered_rules']:
            output += f"\n    • {rule}"
    
    if result['top_features']:
        output += f"""
    
    {'─'*width}
    TOP 10 IMPORTANT FEATURES
    {'─'*width}"""
        for i, (feature, importance) in enumerate(result['top_features'], 1):
            bar = "█" * int(importance * 20)
            output += f"\n    {i:2}. {feature:20} │{bar:20}│"
    
    if result['explanation']:
        output += f"""
    
    {'─'*width}
    EXPLANATION
    {'─'*width}
    {result['explanation']}"""
    
    output += f"\n    {'='*width}\n"
    return output


def main():
    """Example usage"""
    
    print("\n" + "="*70)
    print("INTEGRATED ENSEMBLE WITH RULES + EXPLAINABILITY")
    print("="*70)
    
    try:
        ensemble = IntegratedEnsemblePredictor(
            enable_explainability=True,
        )
        
        test_texts = [
            "FDA approves new vaccine after extensive clinical trials",
            "Government secretly implanting microchips in vaccines!!!",
            "Scientists discover new antibiotic resistant strain",
        ]
        
        for text in test_texts:
            result = ensemble.predict(text)
            print(format_prediction_output(result))
            
    except FileNotFoundError as e:
        print(f"⚠️  Models not found: {e}")
        print("\nTo use this, first train the models:")
        print("  1. python src/train_tfidf_model.py")
        print("  2. python src/train_distilbert_model.py")


if __name__ == "__main__":
    main()
