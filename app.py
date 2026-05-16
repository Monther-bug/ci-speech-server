"""
FastAPI server for the wav2vec2 pronunciation classifier.

Endpoints:
    GET  /health                 -> {"status": "ok"}
    POST /predict (multipart)    -> {p_correct, p_incorrect, level, predicted_label}

Run:
    uvicorn app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from inference import PronunciationClassifier, load_thresholds


logger = logging.getLogger("ci_speech.server")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))

MODEL_DIR = os.environ.get("MODEL_DIR", "model")
LABELS_CONFIG_PATH = os.environ.get("LABELS_CONFIG_PATH", "labels_config.json")
THRESHOLDS_PATH = os.environ.get("THRESHOLDS_PATH", "thresholds.json")


class PredictResponse(BaseModel):
    p_correct: float
    p_incorrect: float
    level: str
    predicted_label: str


app = FastAPI(title="ci_speech wav2vec2 server", version="1.0.0")

# Flutter app may run on any host during development; tighten in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_classifier: PronunciationClassifier | None = None


@app.on_event("startup")
def _load_model() -> None:
    global _classifier
    logger.info("loading model from %s", MODEL_DIR)
    _classifier = PronunciationClassifier(
        model_dir=MODEL_DIR,
        labels_config_path=LABELS_CONFIG_PATH,
        thresholds=load_thresholds(THRESHOLDS_PATH),
    )
    logger.info("model ready")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _classifier is not None}


@app.post("/predict", response_model=PredictResponse)
async def predict(audio: UploadFile = File(...)) -> PredictResponse:
    if _classifier is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    wav_bytes = await audio.read()
    if not wav_bytes:
        raise HTTPException(status_code=400, detail="empty audio payload")
    try:
        result = _classifier.predict_from_wav_bytes(wav_bytes)
    except Exception as exc:
        logger.exception("prediction failed")
        raise HTTPException(status_code=400, detail=f"prediction failed: {exc}")
    return PredictResponse(
        p_correct=result.p_correct,
        p_incorrect=result.p_incorrect,
        level=result.level,
        predicted_label=result.predicted_label,
    )
