"""
DistilBERT Inference Module
Production-ready inference for fake news detection

Provides:
- Fast inference with batching
- Confidence scoring
- Memory-efficient processing
- Batch prediction with progress tracking
"""

import torch
import json
import os
from typing import List, Tuple, Dict
from pathlib import Path
from tqdm import tqdm

from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
)


class DistilBERTInference:
    """Production-ready DistilBERT inference engine"""
    
    def __init__(self, model_path: str = None):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to saved model directory
        """
        if model_path is None:
            model_path = "models/saved/distilbert_fake_news_classifier.pt"
        
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Loading DistilBERT model from {model_path}...")
        print(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.model = DistilBertForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Load config if available
        config_path = os.path.join(model_path, "training_config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.config = json.load(f)
        else:
            self.config = {
                "max_seq_length": 128,
                "batch_size": 32,
            }
        
        print(f"Model loaded successfully")
    
    @torch.no_grad()
    def predict_single(self, text: str) -> Dict:
        """
        Predict on a single text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with prediction, probability, and confidence
        """
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.config["max_seq_length"],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        # Move to device
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        
        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(logits, dim=1)
        
        # Extract values
        pred_label = pred.item()
        prob_fake = probs[0, 0].item()  # Probability of FAKE (class 0)
        prob_real = probs[0, 1].item()  # Probability of REAL (class 1)
        confidence = max(prob_fake, prob_real)
        
        return {
            "text": text,
            "prediction": pred_label,
            "label": "FAKE" if pred_label == 0 else "REAL",
            "probability_fake": prob_fake,
            "probability_real": prob_real,
            "confidence": confidence,
        }
    
    @torch.no_grad()
    def predict_batch(
        self,
        texts: List[str],
        show_progress: bool = True,
    ) -> List[Dict]:
        """
        Predict on multiple texts
        
        Args:
            texts: List of input texts
            show_progress: Show progress bar
            
        Returns:
            List of prediction dictionaries
        """
        batch_size = self.config["batch_size"]
        results = []
        
        # Process in batches
        iterator = tqdm(
            range(0, len(texts), batch_size),
            desc="Inferencing",
            disable=not show_progress or len(texts) < 10,
        )
        
        for i in iterator:
            batch_texts = texts[i : i + batch_size]
            
            # Tokenize batch
            encodings = self.tokenizer(
                batch_texts,
                max_length=self.config["max_seq_length"],
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            
            # Move to device
            input_ids = encodings["input_ids"].to(self.device)
            attention_mask = encodings["attention_mask"].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            # Process results
            for j, text in enumerate(batch_texts):
                pred_label = preds[j].item()
                prob_fake = probs[j, 0].item()
                prob_real = probs[j, 1].item()
                confidence = max(prob_fake, prob_real)
                
                results.append({
                    "text": text,
                    "prediction": pred_label,
                    "label": "FAKE" if pred_label == 0 else "REAL",
                    "probability_fake": prob_fake,
                    "probability_real": prob_real,
                    "confidence": confidence,
                })
        
        return results
    
    @torch.no_grad()
    def predict_proba(self, texts: List[str]) -> Tuple[List[int], List[float]]:
        """
        Get predictions and probabilities for ensemble use
        
        Args:
            texts: List of input texts
            
        Returns:
            predictions: List of predicted labels (0 or 1)
            probabilities: List of probabilities for FAKE class (0)
        """
        batch_size = self.config["batch_size"]
        predictions = []
        probabilities = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            
            # Tokenize batch
            encodings = self.tokenizer(
                batch_texts,
                max_length=self.config["max_seq_length"],
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            
            # Move to device
            input_ids = encodings["input_ids"].to(self.device)
            attention_mask = encodings["attention_mask"].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            # Collect results
            predictions.extend(preds.cpu().numpy().tolist())
            probabilities.extend(probs[:, 0].cpu().numpy().tolist())  # Prob of FAKE
        
        return predictions, probabilities


def main():
    """Example inference script"""
    
    # Initialize inference
    inference = DistilBERTInference()
    
    # Test texts
    test_texts = [
        "FDA approves new cancer drug after clinical trials",
        "Government hiding cure for all diseases in area 51",
        "Scientists develop biodegradable plastic from seaweed",
        "Celebrities planning secret world government takeover",
    ]
    
    print("\n" + "="*70)
    print("SINGLE PREDICTIONS")
    print("="*70)
    
    for text in test_texts[:2]:
        result = inference.predict_single(text)
        print(f"\nText: {text}")
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"  → Prob(FAKE): {result['probability_fake']:.4f}")
        print(f"  → Prob(REAL): {result['probability_real']:.4f}")
    
    print("\n" + "="*70)
    print("BATCH PREDICTIONS")
    print("="*70)
    
    results = inference.predict_batch(test_texts)
    for result in results:
        print(f"\n{result['label']:5} ({result['confidence']:.0%}): {result['text'][:50]}...")
    
    print("\n" + "="*70)
    print("PROBABILITY SCORES (For Ensemble)")
    print("="*70)
    
    preds, probs = inference.predict_proba(test_texts)
    for text, pred, prob in zip(test_texts, preds, probs):
        label = "FAKE" if pred == 0 else "REAL"
        print(f"{label:5} (prob={prob:.4f}): {text[:50]}...")


if __name__ == "__main__":
    main()
