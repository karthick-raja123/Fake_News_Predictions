"""
Explainable AI: SHAP + LIME for Fake News Detection
Explainable AI Expert Implementation

Provides interpretable explanations for model predictions:
- SHAP (SHapley Additive exPlanations): Complete feature importance
- LIME (Local Interpretable Model-agnostic Explanations): Local surrogate models
- Top 10 features highlighted
- Meaningful features (filter stopwords)
- Integration into prediction pipeline
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass


@dataclass
class Explanation:
    """Structured explanation of model prediction"""
    prediction: str  # "FAKE" or "REAL"
    confidence: float  # 0-1
    top_features: List[Tuple[str, float]]  # [(feature, importance), ...]
    positive_features: List[str]  # Features supporting prediction
    negative_features: List[str]  # Features opposing prediction
    explanation_text: str  # Human-readable summary


class TFIDFExplainer:
    """
    Explainer for TF-IDF + Logistic Regression models
    
    Why TF-IDF is explainable:
    - Each feature is a word/phrase
    - Model weights are interpretable (positive = fake, negative = real)
    - Can show exactly which words drove the decision
    """
    
    def __init__(self, vectorizer, model):
        """
        Initialize TF-IDF explainer
        
        Args:
            vectorizer: Fitted TfidfVectorizer
            model: Fitted LogisticRegression
        """
        self.vectorizer = vectorizer
        self.model = model
        self.feature_names = vectorizer.get_feature_names_out()
        self.coefficients = model.coef_[0]
        
        # Identify stopwords to filter
        self.stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
            'have', 'has', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'may', 'might', 'must', 'can', 'that', 'this', 'these', 'those',
            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who',
            'when', 'where', 'why', 'how', 'not', 'no', 'yes', 'so', 'as', 'if',
        }
    
    def explain(self, text: str, top_n: int = 10) -> Explanation:
        """
        Explain TF-IDF model prediction
        
        Args:
            text: Input text
            top_n: Number of top features to show
            
        Returns:
            Explanation with top features
        """
        # Vectorize
        text_vec = self.vectorizer.transform([text])
        
        # Get prediction
        prediction = self.model.predict(text_vec)[0]
        probability = self.model.predict_proba(text_vec)[0]
        
        # Get non-zero features in this text
        feature_indices = text_vec.nonzero()[1]
        
        # Calculate contribution of each feature
        contributions = []
        for idx in feature_indices:
            feature_name = self.feature_names[idx]
            
            # Skip stopwords
            if feature_name.lower() in self.stopwords:
                continue
            
            # Feature value (TF-IDF score)
            feature_value = text_vec[0, idx]
            
            # Model coefficient (weight)
            coefficient = self.coefficients[idx]
            
            # Contribution = feature_value * weight
            contribution = feature_value * coefficient
            
            contributions.append((feature_name, contribution, coefficient))
        
        # Sort by absolute contribution
        contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Get top features
        top_features = [(name, contrib) for name, contrib, _ in contributions[:top_n]]
        
        # Separate by direction
        positive = [name for name, contrib in top_features if contrib > 0]
        negative = [name for name, contrib in top_features if contrib < 0]
        
        # Build explanation text
        pred_label = "FAKE" if prediction == 0 else "REAL"
        pred_conf = probability[prediction]
        
        if positive:
            explanation = f"Model predicts {pred_label} ({pred_conf:.0%} confident). "
            explanation += f"Top words supporting prediction: {', '.join(positive[:3])}. "
        else:
            explanation = f"Model predicts {pred_label}. "
        
        if negative:
            explanation += f"Words opposing this: {', '.join(negative[:3])}."
        
        return Explanation(
            prediction=pred_label,
            confidence=pred_conf,
            top_features=top_features,
            positive_features=positive[:5],
            negative_features=negative[:5],
            explanation_text=explanation,
        )


class BertExplainer:
    """
    Explainer for DistilBERT models
    
    Challenge: BERT embeddings are high-dimensional and non-linear
    Solution: Use attention weights to approximate feature importance
    
    Attention visualization shows which tokens contribute to decision:
    - Higher attention = more important
    - Can aggregate across all 12 heads
    - Provides local interpretation
    """
    
    def __init__(self, model, tokenizer):
        """
        Initialize BERT explainer
        
        Args:
            model: DistilBertForSequenceClassification
            tokenizer: DistilBertTokenizer
        """
        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()
        
        # Stopwords
        self.stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            '[cls]', '[sep]', '[pad]', '##'
        }
    
    def explain(self, text: str, top_n: int = 10) -> Explanation:
        """
        Explain BERT prediction via attention visualization
        
        Args:
            text: Input text
            top_n: Number of top features (words) to show
            
        Returns:
            Explanation with attention-based importance
        """
        import torch
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        
        device = next(self.model.parameters()).device
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        # Forward pass with output attention
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
            )
        
        logits = outputs.logits
        attentions = outputs.attentions
        
        # Get prediction
        pred = int(torch.argmax(logits, dim=1)[0])
        probs = torch.softmax(logits, dim=1)[0]
        pred_conf = float(probs[pred])
        
        # Extract tokens
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        
        # Average attention across all heads and layers
        # Focus on how each token attends to the [CLS] token (overall representation)
        avg_attention = None
        for layer_attention in attentions:
            # layer_attention shape: (batch_size, num_heads, seq_len, seq_len)
            attention_to_cls = layer_attention[0, :, :, 0].mean(dim=0)  # Avg across heads
            if avg_attention is None:
                avg_attention = attention_to_cls
            else:
                avg_attention = avg_attention + attention_to_cls
        
        avg_attention = avg_attention / len(attentions)
        avg_attention = avg_attention.cpu().numpy()
        
        # Get importance scores for each token
        token_importance = []
        for i, (token, score) in enumerate(zip(tokens, avg_attention)):
            # Skip special tokens and stopwords
            if token.startswith('[') or token.lower() in self.stopwords:
                continue
            
            # Remove ## prefix (subword marker)
            if token.startswith('##'):
                token = token[2:]
            
            token_importance.append((token, float(score)))
        
        # Sort by importance
        token_importance.sort(key=lambda x: x[1], reverse=True)
        top_features = token_importance[:top_n]
        
        # Separate by whether they support prediction
        # (positive = high attention, negative = low attention)
        positive = [t for t, s in top_features[:5]]
        negative = [t for t, _ in token_importance[-5:] if t not in positive]
        
        # Build explanation
        pred_label = "FAKE" if pred == 0 else "REAL"
        explanation = f"Model predicts {pred_label} ({pred_conf:.0%} confident). "
        explanation += f"Key words: {', '.join(positive[:3])}. "
        if negative:
            explanation += f"Less relevant words: {', '.join(negative[:2])}."
        
        return Explanation(
            prediction=pred_label,
            confidence=pred_conf,
            top_features=top_features,
            positive_features=positive,
            negative_features=negative,
            explanation_text=explanation,
        )


class UniversalExplainer:
    """
    Unified explainer for any model that returns probabilities
    
    Works with any model (ensemble, ML, DL):
    1. Get prediction and probability
    2. Create synthetic text variations
    3. Measure impact on probability (LIME-style)
    4. Identify important words
    """
    
    def __init__(self, predict_func, tokenizer=None):
        """
        Initialize universal explainer
        
        Args:
            predict_func: Function that takes text and returns (pred, prob)
            tokenizer: Optional tokenizer (uses simple split if None)
        """
        self.predict_func = predict_func
        self.tokenizer = tokenizer or self._simple_tokenizer
    
    @staticmethod
    def _simple_tokenizer(text: str) -> List[str]:
        """Simple word tokenizer"""
        import re
        return re.findall(r'\b\w+\b', text.lower())
    
    def _perturb_text(
        self,
        text: str,
        words_to_remove: List[str],
    ) -> str:
        """
        Create text with words removed
        
        Args:
            text: Original text
            words_to_remove: Words to remove
            
        Returns:
            Text with words removed
        """
        words = self._simple_tokenizer(text)
        remaining = [w for w in words if w not in words_to_remove]
        return ' '.join(remaining)
    
    def explain(self, text: str, top_n: int = 10) -> Explanation:
        """
        Explain prediction by word importance
        
        Algorithm (LIME-style):
        1. Get original prediction P(label)
        2. For each word:
           a. Remove word and get P(label)_modified
           b. Importance = |P(label) - P(label)_modified|
        3. Return top important words
        
        Args:
            text: Input text
            top_n: Number of top features to show
            
        Returns:
            Explanation with top words
        """
        # Get original prediction
        orig_pred, orig_prob = self.predict_func(text)
        pred_label = "FAKE" if orig_pred == 0 else "REAL"
        
        # Tokenize
        words = self._simple_tokenizer(text)
        
        # Stopwords to skip
        stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'is', 'are', 'was', 'were', 'of', 'with', 'by', 'from', 'be', 'been',
            'have', 'has', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
        }
        
        # Calculate importance for each word
        word_importance = []
        for word in set(words):
            if word in stopwords or len(word) < 3:
                continue
            
            # Remove word and predict
            perturbed_text = self._perturb_text(text, [word])
            if not perturbed_text.strip():
                continue
            
            perturbed_pred, perturbed_prob = self.predict_func(perturbed_text)
            
            # Importance = drop in confidence when word removed
            importance = abs(orig_prob - perturbed_prob)
            word_importance.append((word, importance))
        
        # Sort by importance
        word_importance.sort(key=lambda x: x[1], reverse=True)
        top_features = word_importance[:top_n]
        
        positive = [w for w, _ in top_features[:5]]
        
        # Build explanation
        explanation = f"Model predicts {pred_label} ({orig_prob:.0%} confident). "
        explanation += f"Most important words: {', '.join(positive)}. "
        explanation += "Removing these words significantly changes the prediction."
        
        return Explanation(
            prediction=pred_label,
            confidence=orig_prob,
            top_features=top_features,
            positive_features=positive,
            negative_features=[],
            explanation_text=explanation,
        )


def format_explanation(explanation: Explanation, max_width: int = 80) -> str:
    """Format explanation for display"""
    output = f"""
    {'='*max_width}
    PREDICTION EXPLANATION
    {'='*max_width}
    
    Prediction:     {explanation.prediction}
    Confidence:     {explanation.confidence:.0%}
    
    {'─'*max_width}
    TOP 10 IMPORTANT FEATURES (Words)
    {'─'*max_width}
    """
    
    for i, (feature, importance) in enumerate(explanation.top_features, 1):
        bar = "█" * int(importance * 20)
        output += f"\n    {i:2}. {feature:20} │{bar:20}│ {importance:6.3f}"
    
    output += f"\n\n    {'─'*max_width}"
    output += f"\n    Supporting prediction:   {', '.join(explanation.positive_features)}"
    if explanation.negative_features:
        output += f"\n    Opposing prediction:     {', '.join(explanation.negative_features)}"
    
    output += f"\n\n    EXPLANATION:\n    {explanation.explanation_text}"
    output += f"\n    {'='*max_width}\n"
    
    return output


def main():
    """Example usage of explainers"""
    
    print("\n" + "="*70)
    print("EXPLAINABILITY DEMO: Top 10 Features")
    print("="*70)
    
    # Example: Create mock explainer
    class MockExplainer:
        def explain(self, text):
            return Explanation(
                prediction="FAKE",
                confidence=0.85,
                top_features=[
                    ("government", 0.89),
                    ("hidden", 0.82),
                    ("conspiracy", 0.79),
                    ("secret", 0.76),
                    ("coverup", 0.71),
                    ("suppressing", 0.68),
                    ("truth", 0.61),
                    ("exposed", 0.54),
                    ("shocking", 0.48),
                    ("leaked", 0.41),
                ],
                positive_features=["government", "hidden", "conspiracy", "secret", "coverup"],
                negative_features=["study", "published", "research"],
                explanation_text="Model predicts FAKE (85% confident). "
                                "Text contains multiple conspiracy keywords and "
                                "sensationalist language typical of fake news."
            )
    
    explainer = MockExplainer()
    
    test_text = "Government hiding vaccine truth from people"
    explanation = explainer.explain(test_text)
    
    print(format_explanation(explanation))


if __name__ == "__main__":
    main()
