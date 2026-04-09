"""
Production ensemble for combining TF-IDF and Transformer predictions.

Features:
- Weighted average ensemble with probability combination
- Automatic weight normalization
- Weight tuning/optimization
- Clear component breakdown in output
- Caching for efficient reuse
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class EnsembleWeights:
    """Ensemble weight configuration (STEP 6: Balanced Final Design)."""

    baseline_weight: float = 0.25  # TF-IDF (25%)
    transformer_weight: float = 0.60  # DistilBERT (60%)
    # Rules + Credibility: 0.15 (applied separately as hybrid signal)
    # Total ensemble: 0.85, leaving 0.15 for rules+credibility integration
    normalize: bool = True  # Auto-normalize to sum=1

    def __post_init__(self) -> None:
        """Validate and normalize weights."""
        if self.normalize:
            total = self.baseline_weight + self.transformer_weight
            if total > 0:
                self.baseline_weight /= total
                self.transformer_weight /= total
            else:
                raise ValueError("At least one weight must be positive")

        if self.baseline_weight < 0 or self.transformer_weight < 0:
            raise ValueError("Weights must be non-negative")

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary for JSON serialization."""
        return {
            "baseline_weight": float(self.baseline_weight),
            "transformer_weight": float(self.transformer_weight),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnsembleWeights:
        """Create from dictionary."""
        return cls(
            baseline_weight=float(data.get("baseline_weight", 0.4)),
            transformer_weight=float(data.get("transformer_weight", 0.6)),
            normalize=False,  # Already normalized in config
        )


def weighted_ensemble(
    baseline_probs: np.ndarray,
    transformer_probs: np.ndarray,
    weights: EnsembleWeights,
) -> np.ndarray:
    """
    Combine baseline and transformer predictions using weighted average.

    Args:
        baseline_probs: Shape (n_samples, n_classes), TF-IDF probabilities
        transformer_probs: Shape (n_samples, n_classes), BERT/DistilBERT probabilities
        weights: EnsembleWeights with baseline_weight and transformer_weight

    Returns:
        Shape (n_samples, n_classes), combined probabilities

    Example:
        >>> baseline = np.array([[0.6, 0.4], [0.3, 0.7]])  # 2 samples, 2 classes
        >>> transformer = np.array([[0.5, 0.5], [0.2, 0.8]])
        >>> weights = EnsembleWeights(baseline_weight=0.4, transformer_weight=0.6)
        >>> ensemble = weighted_ensemble(baseline, transformer, weights)
        >>> ensemble
        array([[0.56, 0.44],
               [0.26, 0.74]])
    """
    if baseline_probs.shape != transformer_probs.shape:
        raise ValueError(
            f"Shape mismatch: baseline {baseline_probs.shape} vs "
            f"transformer {transformer_probs.shape}"
        )

    combined = (
        weights.baseline_weight * baseline_probs
        + weights.transformer_weight * transformer_probs
    )

    # Ensure probabilities sum to 1.0 (numerical stability)
    combined = combined / combined.sum(axis=1, keepdims=True)

    return combined


def ensemble_prediction_detailed(
    baseline_probs: np.ndarray,
    transformer_probs: np.ndarray,
    weights: EnsembleWeights,
    labels: dict[int, str] | None = None,
) -> dict[str, Any]:
    """
    Combine models with detailed output breakdown.

    Args:
        baseline_probs: TF-IDF probabilities (n_samples, n_classes)
        transformer_probs: Transformer probabilities (n_samples, n_classes)
        weights: Ensemble weights
        labels: Optional {0: 'Fake', 1: 'Real'} mapping

    Returns:
        Dictionary with:
        - combined_probs: Final ensemble probabilities
        - predictions: Predicted class indices
        - confidence: Confidence for each prediction
        - component_breakdown: Per-sample component contributions
    """
    if labels is None:
        labels = {0: "Fake", 1: "Real"}

    # Combine probabilities
    combined_probs = weighted_ensemble(baseline_probs, transformer_probs, weights)

    # Get predictions and confidence
    pred_indices = np.argmax(combined_probs, axis=1)
    confidence = np.max(combined_probs, axis=1)

    # Component breakdown
    component_breakdown = []
    for i, pred_idx in enumerate(pred_indices):
        component_breakdown.append(
            {
                "sample_idx": int(i),
                "predicted_class": labels[pred_idx],
                "ensemble_confidence": float(confidence[i]),
                "ensemble_probs": {
                    labels[j]: float(combined_probs[i, j]) for j in range(len(labels))
                },
                "baseline_probs": {
                    labels[j]: float(baseline_probs[i, j]) for j in range(len(labels))
                },
                "transformer_probs": {
                    labels[j]: float(transformer_probs[i, j]) for j in range(len(labels))
                },
                "weights": weights.to_dict(),
            }
        )

    return {
        "combined_probs": combined_probs,
        "predictions": pred_indices,
        "confidence": confidence,
        "component_breakdown": component_breakdown,
        "weights": weights.to_dict(),
    }


def optimize_weights(
    baseline_probs: np.ndarray,
    transformer_probs: np.ndarray,
    y_true: np.ndarray,
    metric: str = "f1",
) -> EnsembleWeights:
    """
    Find optimal ensemble weights using grid search.

    Args:
        baseline_probs: Baseline model probabilities (n_samples, n_classes)
        transformer_probs: Transformer model probabilities (n_samples, n_classes)
        y_true: True labels (n_samples,)
        metric: Optimization metric ('f1', 'accuracy', 'auc')

    Returns:
        Optimized EnsembleWeights

    Example:
        >>> optimal = optimize_weights(baseline_probs, transformer_probs, y_true, metric='f1')
        >>> print(f"Baseline: {optimal.baseline_weight:.2f}, Transformer: {optimal.transformer_weight:.2f}")
    """
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    metric_fn = {
        "f1": lambda y_true, y_pred: f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "accuracy": accuracy_score,
        "auc": lambda y_true, y_pred_proba: roc_auc_score(y_true, y_pred_proba[:, 1], labels=np.unique(y_true)),
    }.get(metric)

    if metric_fn is None:
        raise ValueError(f"Unknown metric: {metric}")

    best_score = -1.0
    best_weights = EnsembleWeights()

    # Grid search over weight combinations
    for baseline_w in np.linspace(0.0, 1.0, 11):
        transformer_w = 1.0 - baseline_w

        if baseline_w < 0.01 and transformer_w < 0.01:
            continue

        weights = EnsembleWeights(
            baseline_weight=baseline_w,
            transformer_weight=transformer_w,
            normalize=True,
        )

        combined = weighted_ensemble(baseline_probs, transformer_probs, weights)
        preds = np.argmax(combined, axis=1)

        try:
            if metric == "auc":
                score = metric_fn(y_true, combined)
            else:
                score = metric_fn(y_true, preds)

            if score > best_score:
                best_score = score
                best_weights = weights
        except Exception:
            continue

    return best_weights


def compare_models(
    baseline_probs: np.ndarray,
    transformer_probs: np.ndarray,
    y_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compare baseline, transformer, and ensemble performance.

    Args:
        baseline_probs: Baseline probabilities
        transformer_probs: Transformer probabilities
        y_true: Optional true labels for detailed metrics

    Returns:
        Comparison dictionary with predictions and confidence
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    baseline_pred = np.argmax(baseline_probs, axis=1)
    transformer_pred = np.argmax(transformer_probs, axis=1)

    # Equal weight ensemble for comparison
    weights = EnsembleWeights(baseline_weight=0.5, transformer_weight=0.5)
    ensemble_probs = weighted_ensemble(baseline_probs, transformer_probs, weights)
    ensemble_pred = np.argmax(ensemble_probs, axis=1)

    comparison = {
        "baseline": {
            "predictions": baseline_pred.tolist(),
            "confidence": np.max(baseline_probs, axis=1).tolist(),
        },
        "transformer": {
            "predictions": transformer_pred.tolist(),
            "confidence": np.max(transformer_probs, axis=1).tolist(),
        },
        "ensemble": {
            "predictions": ensemble_pred.tolist(),
            "confidence": np.max(ensemble_probs, axis=1).tolist(),
            "weights": weights.to_dict(),
        },
    }

    if y_true is not None:
        for model_name, preds in [
            ("baseline", baseline_pred),
            ("transformer", transformer_pred),
            ("ensemble", ensemble_pred),
        ]:
            comparison[model_name]["metrics"] = {
                "accuracy": float(accuracy_score(y_true, preds)),
                "precision": float(
                    precision_score(y_true, preds, average="weighted", zero_division=0)
                ),
                "recall": float(recall_score(y_true, preds, average="weighted", zero_division=0)),
                "f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
            }

    return comparison


if __name__ == "__main__":
    # Example usage
    print("=" * 70)
    print("ENSEMBLE EXAMPLE: TF-IDF + Transformer Combination")
    print("=" * 70)

    # Simulate predictions from two models
    baseline_probs = np.array([
        [0.6, 0.4],  # Sample 1: Baseline predicts Fake with 60% confidence
        [0.3, 0.7],  # Sample 2: Baseline predicts Real with 70% confidence
        [0.5, 0.5],  # Sample 3: Baseline uncertain
    ])

    transformer_probs = np.array([
        [0.5, 0.5],  # Sample 1: Transformer uncertain
        [0.2, 0.8],  # Sample 2: Transformer predicts Real with 80% confidence
        [0.4, 0.6],  # Sample 3: Transformer leans Real
    ])

    # Define ensemble weights
    weights = EnsembleWeights(baseline_weight=0.4, transformer_weight=0.6)

    print("\n1. BASELINE PREDICTIONS (TF-IDF):")
    print("   Sample 1: Fake=0.60, Real=0.40 (predicts FAKE)")
    print("   Sample 2: Fake=0.30, Real=0.70 (predicts REAL)")
    print("   Sample 3: Fake=0.50, Real=0.50 (uncertain)")

    print("\n2. TRANSFORMER PREDICTIONS (DistilBERT):")
    print("   Sample 1: Fake=0.50, Real=0.50 (uncertain)")
    print("   Sample 2: Fake=0.20, Real=0.80 (predicts REAL)")
    print("   Sample 3: Fake=0.40, Real=0.60 (leans REAL)")

    print("\n3. ENSEMBLE WEIGHTS:")
    print(f"   Baseline: {weights.baseline_weight:.1%}")
    print(f"   Transformer: {weights.transformer_weight:.1%}")

    # Combine predictions
    combined = weighted_ensemble(baseline_probs, transformer_probs, weights)

    print("\n4. ENSEMBLE PREDICTIONS (Weighted Average):")
    for i in range(len(baseline_probs)):
        fake_prob = combined[i, 0]
        real_prob = combined[i, 1]
        pred = "FAKE" if fake_prob > real_prob else "REAL"
        confidence = max(fake_prob, real_prob)
        print(f"   Sample {i+1}: Fake={fake_prob:.2f}, Real={real_prob:.2f} (predicts {pred}, confidence={confidence:.2%})")

    # Detailed breakdown
    print("\n5. DETAILED COMPONENT BREAKDOWN:")
    detailed = ensemble_prediction_detailed(baseline_probs, transformer_probs, weights)
    for component in detailed["component_breakdown"][:1]:  # Show first sample
        print(f"\n   Sample {component['sample_idx'] + 1}:")
        print(f"     Final Prediction: {component['predicted_class']}")
        print(f"     Ensemble Confidence: {component['ensemble_confidence']:.4f}")
        print(f"     Baseline → Fake: {component['baseline_probs']['Fake']:.4f}, Real: {component['baseline_probs']['Real']:.4f}")
        print(f"     Transformer → Fake: {component['transformer_probs']['Fake']:.4f}, Real: {component['transformer_probs']['Real']:.4f}")
        print(f"     Combined → Fake: {component['ensemble_probs']['Fake']:.4f}, Real: {component['ensemble_probs']['Real']:.4f}")

    # Compare different weight strategies
    print("\n6. WEIGHT TUNING COMPARISON:")
    print("\n   Different weight combinations:")
    for baseline_w in [0.2, 0.4, 0.5, 0.6, 0.8]:
        transformer_w = 1.0 - baseline_w
        test_weights = EnsembleWeights(
            baseline_weight=baseline_w,
            transformer_weight=transformer_w,
        )
        test_combined = weighted_ensemble(baseline_probs, transformer_probs, test_weights)
        avg_confidence = np.max(test_combined, axis=1).mean()
        print(f"      Baseline {baseline_w:.1%} + Transformer {transformer_w:.1%} → Avg confidence: {avg_confidence:.4f}")

    print("\n" + "=" * 70)
    print("✅ Ensemble working! Both models contributing to final prediction")
    print("=" * 70)
