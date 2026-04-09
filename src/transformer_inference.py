"""Cached transformer inference helpers for fake news classification."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class TransformerInferenceConfig:
    """Configuration for transformer inference."""

    model_name_or_path: str | Path
    max_length: int = 256
    batch_size: int = 16
    device: str = "cpu"


@lru_cache(maxsize=8)
def _load_transformer_components(
    model_name_or_path: str,
    device: str,
) -> tuple[Any, Any]:
    """Load and cache the Hugging Face tokenizer + model."""

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path
    )
    model.to(torch.device(device))
    model.eval()
    return tokenizer, model


class TransformerTextClassifier:
    """Reusable DistilBERT/BERT inference wrapper with probability outputs."""

    def __init__(self, config: TransformerInferenceConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.tokenizer, self.model = _load_transformer_components(
            str(config.model_name_or_path),
            str(self.device),
        )

    @property
    def is_loaded(self) -> bool:
        return self.tokenizer is not None and self.model is not None

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 2), dtype=float)

        probabilities: list[np.ndarray] = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start : start + self.config.batch_size]
            encoded = self.tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            )
            encoded = {
                key: value.to(self.device)
                for key, value in encoded.items()
            }

            with torch.no_grad():
                logits = self.model(**encoded).logits
                batch_probs = (
                    torch.softmax(logits, dim=1)
                    .detach()
                    .cpu()
                    .numpy()
                )
            probabilities.append(batch_probs)

        return np.vstack(probabilities)


def load_transformer_classifier(
    model_name_or_path: str | Path,
    *,
    max_length: int = 256,
    batch_size: int = 16,
    device: str | None = None,
) -> TransformerTextClassifier:
    """Create a cached transformer classifier for repeated inference."""

    resolved_device = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    return TransformerTextClassifier(
        TransformerInferenceConfig(
            model_name_or_path=str(model_name_or_path),
            max_length=max_length,
            batch_size=batch_size,
            device=resolved_device,
        )
    )
