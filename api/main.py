from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.prediction import HybridFakeNewsPredictor, PredictionConfig


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="News article content")


class ExplainRequest(BaseModel):
    text: str = Field(..., min_length=1, description="News article content")
    num_features: int = Field(10, ge=1, le=50)


class APIState:
    def __init__(self) -> None:
        self.predictor: HybridFakeNewsPredictor | None = None
        self.lock = Lock()


state = APIState()

app = FastAPI(
    title="Fake News Detection API",
    version="1.0.0",
    description="Hybrid Fake News detection API with SHAP and LIME explainability.",
)


def _resolve_artifacts_dir() -> Path:
    env_value = os.getenv("HYBRID_ARTIFACTS_DIR")
    if env_value:
        return Path(env_value).expanduser().resolve()
    return (Path(__file__).resolve().parents[1] / "models" / "saved" / "hybrid").resolve()


def _load_predictor() -> HybridFakeNewsPredictor:
    artifacts_dir = _resolve_artifacts_dir()
    config = PredictionConfig(artifacts_dir=artifacts_dir)
    return HybridFakeNewsPredictor(config=config)


def get_predictor() -> HybridFakeNewsPredictor:
    if state.predictor is None:
        with state.lock:
            if state.predictor is None:
                state.predictor = _load_predictor()
    return state.predictor


@app.on_event("startup")
def startup_event() -> None:
    # Preload once for low-latency first request.
    get_predictor()


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        predictor = get_predictor()
        config = asdict(predictor.config)
        config["artifacts_dir"] = str(config["artifacts_dir"])
        return {
            "status": "ok",
            "model_loaded": True,
            "artifacts_dir": config["artifacts_dir"],
        }
    except Exception as exc:  # pragma: no cover
        return {
            "status": "error",
            "model_loaded": False,
            "error": str(exc),
        }


@app.post("/predict")
def predict(payload: PredictRequest) -> dict[str, Any]:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Input text must not be empty.")

    try:
        predictor = get_predictor()
        result = predictor.predict(text)
        return {
            "ok": True,
            "result": result,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts unavailable: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.post("/explain")
def explain(payload: ExplainRequest) -> dict[str, Any]:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Input text must not be empty.")

    try:
        predictor = get_predictor()
        result = predictor.explain(text=text, num_features=payload.num_features)
        return {
            "ok": True,
            "result": result,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts unavailable: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Explanation failed: {exc}") from exc
