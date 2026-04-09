"""
Production ensemble API integration examples.
Shows how to use the weighted ensemble in real applications.
"""

import json
from typing import Any

import numpy as np

from src.ensemble import EnsembleWeights, weighted_ensemble
from src.prediction import HybridFakeNewsPredictor, PredictionConfig


class EnsembleAPIWrapper:
    """
    Clean API wrapper for ensemble predictions.
    
    Handles:
    - Caching the model
    - Formatting responses
    - Configurable ensemble weights
    - Detailed breakdown of model contributions
    """

    def __init__(
        self,
        baseline_weight: float = 0.4,
        transformer_weight: float = 0.6,
    ):
        """Initialize with custom weights."""
        self.predictor = HybridFakeNewsPredictor(PredictionConfig())
        
        # Override weights if custom ones provided
        if baseline_weight > 0 or transformer_weight > 0:
            total = baseline_weight + transformer_weight
            self.predictor.baseline_weight = baseline_weight / total
            self.predictor.transformer_weight = transformer_weight / total

    def predict_single(
        self,
        text: str,
        include_components: bool = True,
    ) -> dict[str, Any]:
        """
        Predict for a single text.

        Args:
            text: Input text to classify
            include_components: Include baseline/transformer/weight breakdown

        Returns:
            Prediction result with optional component details
        """
        result = self.predictor.predict(text)

        if not include_components:
            # Minimal response
            return {
                "prediction": result["label"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
            }

        # Full response with ensemble details
        return {
            "prediction": result["label"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "ensemble": {
                "baseline_weight": result["component_probabilities"]["ensemble_weights"][
                    "baseline_weight"
                ],
                "transformer_weight": result["component_probabilities"]["ensemble_weights"][
                    "transformer_weight"
                ],
                "transformer_available": result["component_probabilities"]["transformer_loaded"],
                "baseline_probs": result["component_probabilities"]["baseline"],
                "transformer_probs": result["component_probabilities"]["transformer"],
            },
        }

    def predict_batch(
        self,
        texts: list[str],
        include_components: bool = False,
    ) -> list[dict[str, Any]]:
        """Predict for multiple texts efficiently."""
        return [
            self.predict_single(text, include_components=include_components)
            for text in texts
        ]

    def get_ensemble_stats(self) -> dict[str, Any]:
        """Get current ensemble configuration and model status."""
        return {
            "baseline_weight": float(self.predictor.baseline_weight),
            "transformer_weight": float(self.predictor.transformer_weight),
            "transformer_loaded": self.predictor.transformer is not None,
            "baseline_model": "TF-IDF (5000 features, 1-2 grams)",
            "transformer_model": (
                str(self.predictor.transformer_source)
                if self.predictor.transformer_source
                else "None"
            ),
        }


# Example usage in FastAPI
def example_fastapi_integration() -> str:
    """Show how to integrate with FastAPI."""
    code = '''
# ============================================================================
# FastAPI Integration Example
# ============================================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ensemble_api import EnsembleAPIWrapper

app = FastAPI()

# Initialize once with custom weights
api = EnsembleAPIWrapper(baseline_weight=0.4, transformer_weight=0.6)

class TextInput(BaseModel):
    text: str
    include_details: bool = False

@app.post("/predict")
async def predict(input: TextInput):
    """Predict fake news with ensemble."""
    if not input.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    result = api.predict_single(
        input.text,
        include_components=input.include_details
    )
    return {"ok": True, "result": result}

@app.post("/predict-batch")
async def predict_batch(inputs: dict):
    """Batch predictions."""
    texts = inputs.get("texts", [])
    if not texts:
        raise HTTPException(status_code=400, detail="No texts provided")
    
    results = api.predict_batch(texts)
    return {"ok": True, "results": results, "count": len(results)}

@app.get("/ensemble-stats")
async def ensemble_stats():
    """Get current ensemble configuration."""
    return {"ok": True, "stats": api.get_ensemble_stats()}

# Usage:
# uvicorn app:app --reload
# curl -X POST http://localhost:8000/predict \\
#   -H "Content-Type: application/json" \\
#   -d '{"text": "Breaking news...", "include_details": true}'
'''
    return code


# Example usage in Flask
def example_flask_integration() -> str:
    """Show how to integrate with Flask."""
    code = '''
from flask import Flask, request, jsonify
from ensemble_api import EnsembleAPIWrapper

app = Flask(__name__)
api = EnsembleAPIWrapper(baseline_weight=0.4, transformer_weight=0.6)

@app.route("/predict", methods=["POST"])
def predict():
    """Predict fake news."""
    data = request.json
    text = data.get("text", "").strip()
    
    if not text:
        return jsonify({"error": "Empty text"}), 400
    
    result = api.predict_single(text, include_components=True)
    return jsonify({"ok": True, "result": result})

@app.route("/stats", methods=["GET"])
def stats():
    """Get ensemble stats."""
    return jsonify({"ok": True, "stats": api.get_ensemble_stats()})

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)

# Usage:
# python app.py
# curl -X POST http://localhost:5000/predict \\
#   -H "Content-Type: application/json" \\
#   -d '{"text": "Breaking news..."}'
'''
    return code


if __name__ == "__main__":
    print("=" * 80)
    print("PRODUCTION ENSEMBLE API EXAMPLES")
    print("=" * 80)

    # Example 1: Direct usage
    print("\n1. DIRECT PYTHON USAGE")
    print("-" * 80)

    api = EnsembleAPIWrapper(baseline_weight=0.4, transformer_weight=0.6)

    texts = [
        "Breaking: Scientists discover miracle cure for disease",
        "Climate study warns of warming impacts",
        "Celebrity shocking behavior revealed (you won't believe it!)",
    ]

    print("\nSingle predictions:")
    for text in texts[:1]:
        result = api.predict_single(text, include_components=True)
        print(f"\nText: {text[:60]}...")
        print(json.dumps(result, indent=2))

    print("\n" + "-" * 80)
    print("\nBatch predictions:")
    results = api.predict_batch(texts, include_components=False)
    print(f"Processed {len(results)} texts:")
    for text, result in zip(texts, results):
        print(f"  {text[:50]}... -> {result['prediction']} ({result['confidence']:.2%})")

    # Example 2: Ensemble stats
    print("\n" + "-" * 80)
    print("\n2. ENSEMBLE CONFIGURATION")
    print("-" * 80)
    stats = api.get_ensemble_stats()
    print(json.dumps(stats, indent=2))

    # Example 3: FastAPI code
    print("\n" + "-" * 80)
    print("\n3. FASTAPI INTEGRATION EXAMPLE")
    print("-" * 80)
    print(example_fastapi_integration())

    # Example 4: Flask code
    print("\n" + "-" * 80)
    print("\n4. FLASK INTEGRATION EXAMPLE")
    print("-" * 80)
    print(example_flask_integration())

    # Example 5: Weight tuning
    print("\n" + "-" * 80)
    print("\n5. HOW TO TUNE WEIGHTS")
    print("-" * 80)

    print("""
Step 1: Try different weight combinations
──────────────────────────────────────────
    for baseline_w in [0.2, 0.4, 0.5, 0.6, 0.8]:
        api = EnsembleAPIWrapper(
            baseline_weight=baseline_w,
            transformer_weight=1-baseline_w
        )
        # Test on validation set
        results = api.predict_batch(validation_texts)
        # Calculate F1, accuracy, etc.

Step 2: Find the best weight combination
────────────────────────────────────────
    from src.ensemble import optimize_weights
    
    baseline_probs = predictor.baseline.predict_proba(X_val)
    transformer_probs = predictor.transformer.predict_proba(X_val)
    
    optimal = optimize_weights(
        baseline_probs,
        transformer_probs,
        y_val,
        metric="f1"
    )

Step 3: Save optimal weights
────────────────────────────
    api = EnsembleAPIWrapper(
        baseline_weight=optimal.baseline_weight,
        transformer_weight=optimal.transformer_weight
    )
    # Use in production
""")

    print("\n" + "=" * 80)
    print("✅ ENSEMBLE API READY FOR PRODUCTION")
    print("=" * 80)
