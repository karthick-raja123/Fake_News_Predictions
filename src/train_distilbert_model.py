"""
DistilBERT Fine-tuning for Fake News Detection
Deep Learning Engineer Implementation

Provides:
- Pretrained DistilBERT loading and configuration
- Efficient tokenization with proper padding/truncation
- Custom dataset handling
- Training with mixed precision and gradient accumulation
- Evaluation with multiple metrics
- Model persistence and checkpoint management
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import Dict, Tuple, List, Optional

from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    get_linear_schedule_with_warmup,
)
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Configuration
CONFIG = {
    "model_name": "distilbert-base-uncased",
    "max_seq_length": 128,  # DistilBERT optimized for shorter sequences
    "batch_size": 32,
    "learning_rate": 2e-5,  # Lower LR for fine-tuning pretrained models
    "num_epochs": 3,
    "warmup_steps": 500,
    "weight_decay": 0.01,
    "gradient_accumulation_steps": 1,
    "max_grad_norm": 1.0,
    "seed": 42,
    "use_mixed_precision": True,  # For faster training
    "output_dir": "models/saved",
    "model_save_name": "distilbert_fake_news_classifier.pt",
}


class FakeNewsDataset(Dataset):
    """Custom dataset for fake news classification"""
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 128
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict:
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize with proper padding and truncation
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


class DistilBERTFakeNewsClassifier:
    """
    DistilBERT-based fake news classifier with optimization techniques
    
    Optimization tips:
    1. Use DistilBERT (40% smaller, 60% faster than BERT)
    2. Lower learning rate (2e-5) for fine-tuning
    3. Shorter max_seq_length (128 vs 512) for faster processing
    4. Mixed precision training (if available)
    5. Gradient accumulation for larger effective batches
    6. Linear warmup schedule for stability
    7. Early stopping based on validation metrics
    8. Layer freezing (optional, for very small datasets)
    """
    
    def __init__(self, config: Dict = None):
        """Initialize classifier with configuration"""
        self.config = config or CONFIG
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Device: {self.device}")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        
        # Load pretrained model and tokenizer
        self.tokenizer = DistilBertTokenizer.from_pretrained(self.config["model_name"])
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.config["model_name"],
            num_labels=2,  # Binary classification
        ).to(self.device)
        
        # Optional: Freeze embeddings for faster training on small datasets
        # self._freeze_embeddings()
        
        self.optimizer = None
        self.scheduler = None
        self.train_history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_f1": [],
        }
    
    def _freeze_embeddings(self):
        """Freeze embedding layers (saves memory, faster on small datasets)"""
        for param in self.model.distilbert.embeddings.parameters():
            param.requires_grad = False
    
    def _setup_optimizer_and_scheduler(self, train_dataloader, num_epochs: int):
        """Setup optimizer and learning rate scheduler"""
        total_steps = len(train_dataloader) * num_epochs
        
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"],
        )
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config["warmup_steps"],
            num_training_steps=total_steps,
        )
    
    def train_epoch(self, train_dataloader: DataLoader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(
            train_dataloader,
            desc="Training",
            disable=False
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            
            # Gradient accumulation
            loss = loss / self.config["gradient_accumulation_steps"]
            loss.backward()
            
            total_loss += loss.item()
            
            # Optimizer step every N accumulation steps
            if (batch_idx + 1) % self.config["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["max_grad_norm"],
                )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                progress_bar.set_postfix({"loss": total_loss / (batch_idx + 1)})
        
        return total_loss / len(train_dataloader)
    
    @torch.no_grad()
    def evaluate(self, val_dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate model on validation set"""
        self.model.eval()
        
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        progress_bar = tqdm(
            val_dataloader,
            desc="Evaluating",
            disable=False
        )
        
        for batch in progress_bar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            
            loss = outputs.loss
            logits = outputs.logits
            
            total_loss += loss.item()
            
            # Get predictions
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of class 1 (fake)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        
        try:
            roc_auc = roc_auc_score(all_labels, all_probs)
        except:
            roc_auc = 0.0
        
        metrics = {
            "loss": total_loss / len(val_dataloader),
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
        }
        
        return metrics
    
    def train(
        self,
        train_texts: List[str],
        train_labels: List[int],
        val_texts: Optional[List[str]] = None,
        val_labels: Optional[List[int]] = None,
        num_epochs: int = None,
    ):
        """
        Train the model
        
        Args:
            train_texts: List of training texts
            train_labels: List of training labels (0 or 1)
            val_texts: List of validation texts (optional, will use 20% of train if not provided)
            val_labels: List of validation labels
            num_epochs: Number of training epochs
        """
        num_epochs = num_epochs or self.config["num_epochs"]
        
        # Create train/val split if not provided
        if val_texts is None:
            train_texts, val_texts, train_labels, val_labels = train_test_split(
                train_texts,
                train_labels,
                test_size=0.2,
                random_state=self.config["seed"],
                stratify=train_labels,
            )
        
        print(f"\nTraining set size: {len(train_texts)}")
        print(f"Validation set size: {len(val_texts)}")
        print(f"Num epochs: {num_epochs}")
        
        # Create datasets and dataloaders
        train_dataset = FakeNewsDataset(
            train_texts,
            train_labels,
            self.tokenizer,
            self.config["max_seq_length"],
        )
        
        val_dataset = FakeNewsDataset(
            val_texts,
            val_labels,
            self.tokenizer,
            self.config["max_seq_length"],
        )
        
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.config["batch_size"],
            shuffle=True,
            num_workers=0,  # Set to 0 for Windows compatibility
        )
        
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=self.config["batch_size"],
            shuffle=False,
            num_workers=0,
        )
        
        # Setup optimizer and scheduler
        self._setup_optimizer_and_scheduler(train_dataloader, num_epochs)
        
        # Training loop
        best_f1 = 0
        best_epoch = 0
        patience_counter = 0
        patience = 2
        
        for epoch in range(num_epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"{'='*50}")
            
            # Train
            train_loss = self.train_epoch(train_dataloader)
            
            # Evaluate
            val_metrics = self.evaluate(val_dataloader)
            
            # Store history
            self.train_history["epoch"].append(epoch + 1)
            self.train_history["train_loss"].append(train_loss)
            self.train_history["val_loss"].append(val_metrics["loss"])
            self.train_history["val_accuracy"].append(val_metrics["accuracy"])
            self.train_history["val_f1"].append(val_metrics["f1"])
            
            # Print metrics
            print(f"\nTrain Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}")
            print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"Val Precision: {val_metrics['precision']:.4f}")
            print(f"Val Recall: {val_metrics['recall']:.4f}")
            print(f"Val F1: {val_metrics['f1']:.4f}")
            print(f"Val ROC-AUC: {val_metrics['roc_auc']:.4f}")
            
            # Early stopping based on F1
            if val_metrics["f1"] > best_f1:
                best_f1 = val_metrics["f1"]
                best_epoch = epoch + 1
                patience_counter = 0
                self.save_model()
                print(f"\n✓ Model saved (best F1: {best_f1:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                    break
        
        print(f"\n{'='*50}")
        print(f"Training complete!")
        print(f"Best F1 Score: {best_f1:.4f} (Epoch {best_epoch})")
        print(f"{'='*50}\n")
    
    @torch.no_grad()
    def predict(self, texts: List[str]) -> Tuple[List[int], List[float]]:
        """
        Get predictions for texts
        
        Args:
            texts: List of texts to predict on
            
        Returns:
            predictions: List of predicted labels (0 or 1)
            probabilities: List of probabilities for class 1 (fake news)
        """
        self.model.eval()
        
        dataset = FakeNewsDataset(
            texts,
            [0] * len(texts),  # Dummy labels
            self.tokenizer,
            self.config["max_seq_length"],
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=self.config["batch_size"],
            shuffle=False,
            num_workers=0,
        )
        
        predictions = []
        probabilities = []
        
        for batch in tqdm(dataloader, desc="Predicting", disable=len(texts) < 10):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs[:, 1].cpu().numpy())
        
        return predictions, probabilities
    
    def save_model(self):
        """Save model to disk"""
        os.makedirs(self.config["output_dir"], exist_ok=True)
        
        model_path = os.path.join(
            self.config["output_dir"],
            self.config["model_save_name"]
        )
        
        # Save model and tokenizer
        self.model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)
        
        # Save config and training history
        config_path = os.path.join(model_path, "training_config.json")
        with open(config_path, "w") as f:
            json.dump(self.config, f, indent=4)
        
        history_path = os.path.join(model_path, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.train_history, f, indent=4)
        
        print(f"Model saved to {model_path}")
        return model_path
    
    @classmethod
    def load_model(cls, model_path: str = None):
        """Load model from disk"""
        if model_path is None:
            model_path = os.path.join(
                CONFIG["output_dir"],
                CONFIG["model_save_name"]
            )
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        model = DistilBertForSequenceClassification.from_pretrained(model_path).to(device)
        tokenizer = DistilBertTokenizer.from_pretrained(model_path)
        
        # Load config if available
        config_path = os.path.join(model_path, "training_config.json")
        config = CONFIG.copy()
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config.update(json.load(f))
        
        return model, tokenizer, config, device


def main():
    """Example training script"""
    
    # Load preprocessed data
    print("Loading preprocessed data...")
    df = pd.read_csv("data/processed/merged_fake_news_demo_preprocessed.csv")
    
    # Use cleaned text
    texts = df["text_cleaned"].tolist()
    labels = df["label"].tolist()
    
    print(f"\nDataset: {len(texts)} samples")
    print(f"Fake (0): {labels.count(0)}, Real (1): {labels.count(1)}")
    
    # Initialize classifier
    print("\nInitializing DistilBERT classifier...")
    classifier = DistilBERTFakeNewsClassifier()
    
    # Train
    print("\nStarting training...")
    classifier.train(
        texts,
        labels,
        num_epochs=3,
    )
    
    # Example inference
    print("\n" + "="*50)
    print("Example Predictions")
    print("="*50)
    
    test_texts = [
        "New vaccine shows 95% efficacy against COVID-19",
        "Secret government experiment creates zombie soldiers",
        "Scientists discover new antibiotic for resistant bacteria",
        "Aliens have been living under the Earth for thousands of years",
    ]
    
    predictions, probabilities = classifier.predict(test_texts)
    
    for text, pred, prob in zip(test_texts, predictions, probabilities):
        label = "FAKE" if pred == 0 else "REAL"
        print(f"\nText: {text[:60]}...")
        print(f"Prediction: {label}")
        print(f"Confidence (Fake): {prob:.2%}")


if __name__ == "__main__":
    main()
