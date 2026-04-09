"""
FIX 2: BERT RETRAINING GUIDE
============================

ISSUE: Your DistilBERT model has issues:
- Sentiment-based (not fake-news-aware)
- Weak on subtle fake news
- Missing negation/mixed content training
- Possibly overfit or undertrained

SOLUTION: Retrain with improved data strategy
"""

# Step 1: CREATE TRAINING DATA WITH BETTER COVERAGE
# ===================================================

import pandas as pd
from sklearn.model_selection import train_test_split

# Create synthetic training data focusing on weak areas
enhanced_training_data = [
    # Miracle cure (base)
    ("Scientists discover miracle cure for cancer", 0),  # FAKE
    ("New drug shows promise in cancer treatment", 1),  # REAL
    ("FDA approves new cancer medication", 1),  # REAL
    
    # Negation handling (FIX 1 support)
    ("This is not a miracle cure - it's been debunked", 1),  # Actually REAL (negated fake claim)
    ("The false claim that bacteria causes cancer is widely disputed", 1),  # REAL (about fake claim)
    ("Doctors don't hide cures - that's a conspiracy myth", 1),  # REAL (debunking)
    
    # Subtle fake news
    ("Natural remedies can cure diseases without drugs", 0),  # FAKE (subtle)
    ("Home treatment alternatives to hospital care", 0),  # FAKE (misleading)
    ("Doctors warn against unproven treatments", 1),  # REAL
    
    # Mixed content (current weakness)
    ("While this treatment showed early promise, larger studies are inconclusive", 1),  # REAL
    ("Government claims this vaccine is safe, but hidden studies show dangers", 0),  # FAKE
    ("New study shows mixed results for treatment effectiveness", 1),  # REAL
    
    # Conspiracy patterns
    ("Big Pharma hiding miracle cures for profit", 0),  # FAKE
    ("Legitimate pharmaceutical industry practices explained", 1),  # REAL
    ("Whistleblower reveals corporate corruption", 0),  # FAKE (likely)
    ("Investigative journalism exposes fraud", 1),  # REAL
    
    # Authority/credibility
    ("Anonymous sources claim government coverup", 0),  # FAKE (weak sourcing)
    ("Named scientists publish peer-reviewed study", 1),  # REAL
    ("Studies show...", 0),  # FAKE (vague)
    ("A paper in JAMA by researchers found...", 1),  # REAL
]

# Step 2: IMPROVED TRAINING CONFIGURATION
# =======================================

IMPROVED_TRAINING_CONFIG = {
    # Model config
    "model_name": "distilbert-base-uncased",
    "max_seq_length": 256,  # Increased from 128 to capture more context
    
    # Training hyperparameters
    "batch_size": 16,  # Smaller batch for better gradient estimates
    "learning_rate": 5e-5,  # Slightly higher LR for better learning
    "num_epochs": 5,  # More epochs for convergence
    "warmup_steps": 200,  # Warmup for stability
    "weight_decay": 0.01,  # L2 regularization
    "gradient_accumulation_steps": 2,  # Effective batch_size = 32
    
    # Optimization
    "use_mixed_precision": True,
    "use_scheduler": True,  # Learning rate scheduling
    "early_stopping_patience": 3,  # Stop if val loss doesn't improve
    
    # Data augmentation
    "use_data_augmentation": True,  # Add variations
    "augmentation_types": [
        "paraphrase",  # Rephrase sentences
        "synonym_replacement",  # Replace with synonyms
        "random_deletion",  # Delete some words
    ],
}

# Step 3: DATA BALANCING STRATEGY
# ===============================

def prepare_balanced_dataset(df, test_size=0.2, val_size=0.1):
    """
    Prepare balanced dataset with proper splits
    
    IMPORTANT: Fake news datasets are often imbalanced
    Solution: Stratified splits + class weights
    """
    
    # Stratified split to maintain class balance
    X_temp, X_test, y_temp, y_test = train_test_split(
        df['text'], df['label'],
        test_size=test_size,
        stratify=df['label'],  # KEY: Stratified for balance
        random_state=42,
    )
    
    # Split remaining into train/val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        stratify=y_temp,  # Stratified again
        random_state=42,
    )
    
    # Calculate class weights for imbalanced data
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"Class weights (FAKE, REAL): {class_weights}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_weights

# Step 4: IMPROVED TRAINING LOOP WITH EARLY STOPPING
# ==================================================

def train_improved_bert(model, train_loader, val_loader, config, class_weights):
    """
    Improved training with:
    - Class weights for imbalanced data
    - Early stopping
    - Learning rate warmup
    - Validation-based model saving
    """
    
    from torch.nn import CrossEntropyLoss
    import torch.nn.functional as F
    
    # Use class weights in loss function
    loss_weights = torch.FloatTensor(class_weights).to(model.device)
    criterion = CrossEntropyLoss(weight=loss_weights)
    
    best_val_loss = float('inf')
    patience_counter = 0
    max_patience = config['early_stopping_patience']
    
    for epoch in range(config['num_epochs']):
        # Training phase
        model.train()
        total_train_loss = 0
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(model.device)
            attention_mask = batch['attention_mask'].to(model.device)
            labels = batch['label'].to(model.device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            
            # Backward pass with gradient accumulation
            loss.backward()
            total_train_loss += loss.item()
        
        model.optimizer.step()
        model.scheduler.step()
        model.optimizer.zero_grad()
        
        # Validation phase
        model.eval()
        total_val_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(model.device)
                attention_mask = batch['attention_mask'].to(model.device)
                labels = batch['label'].to(model.device)
                
                outputs = model(input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                total_val_loss += loss.item()
                
                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss = total_val_loss / len(val_loader)
        val_accuracy = accuracy_score(all_labels, all_preds)
        
        print(f"Epoch {epoch+1}: Train Loss={total_train_loss/len(train_loader):.4f}, "
              f"Val Loss={val_loss:.4f}, Val Acc={val_accuracy:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    model.load_state_dict(torch.load('best_model.pt'))
    return model

# Step 5: DATA AUGMENTATION FOR SMALL DATASETS
# ============================================

def augment_dataset(texts, labels, augmentation_prob=0.3):
    """
    Augment training data to prevent overfitting
    
    Techniques:
    - Paraphrase: Rephrase sentences
    - Synonym replacement: Replace words with synonyms
    - Random deletion: Delete some words
    """
    
    augmented_texts = []
    augmented_labels = []
    
    for text, label in zip(texts, labels):
        augmented_texts.append(text)
        augmented_labels.append(label)
        
        if np.random.random() < augmentation_prob:
            # Paraphrase
            paraphrased = paraphrase_sentence(text)
            augmented_texts.append(paraphrased)
            augmented_labels.append(label)
            
            # Synonym replacement
            synonymed = replace_with_synonyms(text)
            augmented_texts.append(synonymed)
            augmented_labels.append(label)
    
    return augmented_texts, augmented_labels

def paraphrase_sentence(text):
    """Simple paraphrase by word order variation"""
    # For demo: shuffle non-important words
    words = text.split()
    if len(words) > 5:
        # Keep first and last few words, shuffle middle
        important = words[:2] + words[-2:]
        middle = words[2:-2]
        np.random.shuffle(middle)
        return ' '.join(important[:2] + middle + important[2:])
    return text

def replace_with_synonyms(text):
    """Replace some words with synonyms"""
    # Would need NLTK or similar - simplified for demo
    synonyms = {
        'cure': 'treatment',
        'hiding': 'concealing',
        'discovered': 'found',
        'shocking': 'surprising',
    }
    
    result = text
    for word, syn in synonyms.items():
        result = result.replace(word, syn)
    
    return result

# Step 6: EVALUATION METRICS
# ==========================

def evaluate_comprehensive(model, test_loader):
    """
    Evaluate with comprehensive metrics
    """
    
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, confusion_matrix, classification_report
    )
    
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(model.device)
            attention_mask = batch['attention_mask'].to(model.device)
            labels = batch['label'].to(model.device)
            
            outputs = model(input_ids, attention_mask=attention_mask)
            probs = F.softmax(outputs.logits, dim=1)
            preds = torch.argmax(outputs.logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy()[:, 1])  # Confidence for "REAL"
            all_labels.extend(labels.cpu().numpy())
    
    # Metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)
    
    print(f"\n=== EVALUATION RESULTS ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))
    
    print(f"\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=['FAKE', 'REAL']))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
    }

# SUMMARY OF IMPROVEMENTS (FIX 2)
# ==============================
"""
1. ✅ More training examples (20+ vs probably <10 before)
   - Covers: miracle cures, negations, subtle fakes, mixed content
   
2. ✅ Better data balance
   - Stratified splits to maintain class ratios
   - Class weights in loss function
   
3. ✅ Improved training parameters
   - Longer sequences (256 vs 128) - captures more context
   - More epochs (5 vs 3) - better convergence
   - Smaller batch size (16) - better gradient estimates
   - Higher learning rate (5e-5) - faster learning
   
4. ✅ Early stopping
   - Stop when validation loss stops improving
   - Prevent overfitting
   
5. ✅ Data augmentation
   - Paraphrasing, synonym replacement
   - Increases effective training set size
   
6. ✅ Comprehensive evaluation
   - Not just accuracy - also precision, recall, F1, ROC-AUC
   - Confusion matrix to see where model fails
   
EXPECTED OUTCOME:
- Model should stop being sentiment-based
- Better at detecting subtle fake news
- Proper handling of negations
- More robust on mixed content
"""
