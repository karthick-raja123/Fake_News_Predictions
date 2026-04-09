"""Hybrid training pipeline for fake news detection.

This module trains:
1) A baseline TF-IDF model (Logistic Regression or linear SVM)
2) A Transformer classifier (DistilBERT/BERT)
3) A weighted ensemble of both probability outputs
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

try:
    from .preprocessing import (
        DEFAULT_PROCESSED_DATA_PATH,
        DEFAULT_RAW_DATA_PATH,
        load_raw_data,
        preprocess_dataframe,
        save_processed_data,
    )
except ImportError:  # pragma: no cover - supports direct script execution
    from preprocessing import (  # type: ignore
        DEFAULT_PROCESSED_DATA_PATH,
        DEFAULT_RAW_DATA_PATH,
        load_raw_data,
        preprocess_dataframe,
        save_processed_data,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "models" / "saved" / "hybrid"


@dataclass(frozen=True)
class TrainingConfig:
    raw_data_path: Path = DEFAULT_RAW_DATA_PATH
    processed_data_path: Path = DEFAULT_PROCESSED_DATA_PATH
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    label_column: str = "label"
    text_column: str = "clean_text"
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    baseline_model: str = "logreg"  # logreg|svm
    max_features: int = 20000
    ngram_range: tuple[int, int] = (1, 2)
    transformer_model_name: str = "distilbert-base-uncased"
    max_length: int = 256
    batch_size: int = 16
    learning_rate: float = 2e-5
    epochs: int = 2
    ensemble_weight_baseline: float | None = None


class NewsDataset(Dataset):
    def __init__(self, encodings: dict[str, torch.Tensor], labels: np.ndarray):
        self.encodings = encodings
        self.labels = labels.astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def _ensure_binary_labels(frame: pd.DataFrame, label_column: str) -> pd.DataFrame:
    normalized = frame.copy()
    labels = normalized[label_column]

    if labels.nunique() != 2:
        raise ValueError("Hybrid classifier requires exactly two classes.")

    if not pd.api.types.is_numeric_dtype(labels):
        unique = sorted(labels.unique())
        mapping = {unique[0]: 0, unique[1]: 1}
        normalized[label_column] = labels.map(mapping)
    else:
        normalized[label_column] = labels.astype(int)

    invalid = set(normalized[label_column].unique()) - {0, 1}
    if invalid:
        raise ValueError(f"Labels must be binary (0/1). Found invalid values: {sorted(invalid)}")

    return normalized


def load_training_data(config: TrainingConfig) -> pd.DataFrame:
    if config.processed_data_path.exists():
        frame = pd.read_csv(config.processed_data_path)
    else:
        raw_frame = load_raw_data(config.raw_data_path)
        frame = preprocess_dataframe(raw_frame)
        save_processed_data(frame, config.processed_data_path)

    if config.text_column not in frame.columns:
        if "text" in frame.columns or "title" in frame.columns:
            frame = preprocess_dataframe(frame)
        else:
            raise ValueError(f"Missing text column '{config.text_column}'")

    if config.label_column not in frame.columns:
        raise ValueError(f"Missing label column '{config.label_column}'")

    frame = _ensure_binary_labels(frame, config.label_column)
    frame[config.text_column] = frame[config.text_column].fillna("")
    return frame


def split_data(config: TrainingConfig, frame: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    x = frame[config.text_column].to_numpy()
    y = frame[config.label_column].to_numpy()

    x_train_full, x_test, y_train_full, y_test = train_test_split(
        x,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )

    val_fraction = config.val_size / (1.0 - config.test_size)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=val_fraction,
        random_state=config.random_state,
        stratify=y_train_full,
    )

    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
    }


def build_baseline(config: TrainingConfig) -> Pipeline:
    if config.baseline_model == "logreg":
        classifier = LogisticRegression(max_iter=2000, solver="liblinear", random_state=config.random_state)
    elif config.baseline_model == "svm":
        classifier = SVC(kernel="linear", probability=True, random_state=config.random_state)
    else:
        raise ValueError("baseline_model must be one of: logreg, svm")

    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=config.max_features, ngram_range=config.ngram_range)),
            ("classifier", classifier),
        ]
    )


def _predict_transformer_probabilities(
    model: Any,
    tokenizer: Any,
    texts: np.ndarray,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    all_probs: list[np.ndarray] = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size].tolist()
        tokenized = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tokenized = {key: value.to(device) for key, value in tokenized.items()}

        with torch.no_grad():
            logits = model(**tokenized).logits
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            all_probs.append(probs)

    return np.vstack(all_probs)


def train_transformer(
    config: TrainingConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[Any, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(config.transformer_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.transformer_model_name,
        num_labels=2,
    ).to(device)

    train_encodings = tokenizer(
        x_train.tolist(),
        truncation=True,
        padding=True,
        max_length=config.max_length,
        return_tensors="pt",
    )
    val_encodings = tokenizer(
        x_val.tolist(),
        truncation=True,
        padding=True,
        max_length=config.max_length,
        return_tensors="pt",
    )

    train_dataset = NewsDataset(train_encodings, y_train)
    val_dataset = NewsDataset(val_encodings, y_val)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            input_batch = {k: v.to(device) for k, v in batch.items()}
            output = model(**input_batch)
            loss = output.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item())

        model.eval()
        val_preds: list[int] = []
        val_truth: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                labels = batch["labels"].numpy().tolist()
                val_truth.extend(labels)
                input_batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                logits = model(**input_batch).logits
                preds = torch.argmax(logits, dim=1).detach().cpu().numpy().tolist()
                val_preds.extend(preds)

        val_f1 = f1_score(val_truth, val_preds, zero_division=0)
        avg_train_loss = running_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch + 1}/{config.epochs} | train_loss={avg_train_loss:.4f} | val_f1={val_f1:.4f}")

    return model, tokenizer


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
    except ValueError:
        metrics["roc_auc"] = None

    return metrics


def train_model(config: TrainingConfig) -> dict[str, Any]:
    frame = load_training_data(config)
    split = split_data(config, frame)
    x_train, y_train = split["train"]
    x_val, y_val = split["val"]
    x_test, y_test = split["test"]

    print("Training baseline model...")
    baseline = build_baseline(config)
    baseline.fit(x_train, y_train)

    baseline_val_prob = baseline.predict_proba(x_val)
    baseline_val_pred = np.argmax(baseline_val_prob, axis=1)
    baseline_val_metrics = compute_metrics(y_val, baseline_val_pred, baseline_val_prob)

    print("Training transformer model...")
    transformer_model, tokenizer = train_transformer(config, x_train, y_train, x_val, y_val)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transformer_val_prob = _predict_transformer_probabilities(
        model=transformer_model,
        tokenizer=tokenizer,
        texts=x_val,
        max_length=config.max_length,
        batch_size=config.batch_size,
        device=device,
    )
    transformer_val_pred = np.argmax(transformer_val_prob, axis=1)
    transformer_val_metrics = compute_metrics(y_val, transformer_val_pred, transformer_val_prob)

    if config.ensemble_weight_baseline is not None:
        baseline_weight = config.ensemble_weight_baseline
    else:
        baseline_f1 = max(baseline_val_metrics["f1"], 1e-6)
        transformer_f1 = max(transformer_val_metrics["f1"], 1e-6)
        baseline_weight = baseline_f1 / (baseline_f1 + transformer_f1)

    transformer_weight = 1.0 - baseline_weight

    baseline_test_prob = baseline.predict_proba(x_test)
    baseline_test_pred = np.argmax(baseline_test_prob, axis=1)
    baseline_test_metrics = compute_metrics(y_test, baseline_test_pred, baseline_test_prob)

    transformer_test_prob = _predict_transformer_probabilities(
        model=transformer_model,
        tokenizer=tokenizer,
        texts=x_test,
        max_length=config.max_length,
        batch_size=config.batch_size,
        device=device,
    )
    transformer_test_pred = np.argmax(transformer_test_prob, axis=1)
    transformer_test_metrics = compute_metrics(y_test, transformer_test_pred, transformer_test_prob)

    ensemble_test_prob = baseline_weight * baseline_test_prob + transformer_weight * transformer_test_prob
    ensemble_test_pred = np.argmax(ensemble_test_prob, axis=1)
    ensemble_test_metrics = compute_metrics(y_test, ensemble_test_pred, ensemble_test_prob)

    artifacts_dir = config.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = artifacts_dir / "baseline.joblib"
    transformer_dir = artifacts_dir / "transformer"
    metadata_path = artifacts_dir / "hybrid_config.json"
    metrics_path = artifacts_dir / "metrics.json"
    background_path = artifacts_dir / "explain_background.json"

    joblib.dump(baseline, baseline_path)
    tokenizer.save_pretrained(transformer_dir)
    transformer_model.save_pretrained(transformer_dir)

    metadata = {
        "text_column": config.text_column,
        "label_column": config.label_column,
        "labels": {"0": "Fake", "1": "Real"},
        "ensemble": {
            "baseline_weight": baseline_weight,
            "transformer_weight": transformer_weight,
        },
        "baseline_model": config.baseline_model,
        "transformer_model_name": config.transformer_model_name,
        "max_length": config.max_length,
        "batch_size": config.batch_size,
    }

    summary_metrics = {
        "validation": {
            "baseline": baseline_val_metrics,
            "transformer": transformer_val_metrics,
        },
        "test": {
            "baseline": baseline_test_metrics,
            "transformer": transformer_test_metrics,
            "ensemble": ensemble_test_metrics,
        },
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(summary_metrics, indent=2), encoding="utf-8")

    explain_background = {
        "texts": x_train[: min(200, len(x_train))].tolist(),
        "labels": y_train[: min(200, len(y_train))].tolist(),
    }
    background_path.write_text(json.dumps(explain_background, indent=2), encoding="utf-8")

    result = {
        "artifacts_dir": str(artifacts_dir),
        "baseline_path": str(baseline_path),
        "transformer_dir": str(transformer_dir),
        "metadata_path": str(metadata_path),
        "metrics_path": str(metrics_path),
        "background_path": str(background_path),
        "metrics": summary_metrics,
    }

    print("Hybrid training completed.")
    print(json.dumps(result["metrics"], indent=2))
    return result


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train hybrid fake-news detector (baseline + transformer + ensemble).")
    parser.add_argument("--raw-data", type=Path, default=DEFAULT_RAW_DATA_PATH)
    parser.add_argument("--processed-data", type=Path, default=DEFAULT_PROCESSED_DATA_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--text-column", default="clean_text")
    parser.add_argument("--baseline-model", choices=["logreg", "svm"], default="logreg")
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--ngram-min", type=int, default=1)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--transformer-model-name", default="distilbert-base-uncased")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--ensemble-weight-baseline", type=float, default=None)
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    config = TrainingConfig(
        raw_data_path=args.raw_data,
        processed_data_path=args.processed_data,
        artifacts_dir=args.artifacts_dir,
        label_column=args.label_column,
        text_column=args.text_column,
        baseline_model=args.baseline_model,
        max_features=args.max_features,
        ngram_range=(args.ngram_min, args.ngram_max),
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
        transformer_model_name=args.transformer_model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        ensemble_weight_baseline=args.ensemble_weight_baseline,
    )

    print("Training config:")
    print(json.dumps(asdict(config), indent=2, default=str))
    train_model(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
