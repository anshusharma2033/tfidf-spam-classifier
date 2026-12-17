"""FastAPI application for the trained spam classifier."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/spam_classifier.joblib"))
MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "10000"))
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "32"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Model artifact not found at '{MODEL_PATH}'. "
            "Train the model with `python -m src.train` before starting the API."
        )
    try:
        app.state.model = joblib.load(MODEL_PATH)
        logger.info("Loaded model artifact from %s", MODEL_PATH)
    except Exception:
        logger.exception("Could not load model artifact")
        raise
    yield
    app.state.model = None


app = FastAPI(
    title="TF-IDF Spam Classifier API",
    description="Classifies SMS/text messages as spam or ham using a TF-IDF + Naive Bayes pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must not be blank.")
        return value.strip()


class BatchPredictionRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        cleaned = []
        for value in values:
            if not value or not value.strip():
                raise ValueError("Every text must contain non-whitespace characters.")
            if len(value) > MAX_TEXT_LENGTH:
                raise ValueError(f"Each text must be at most {MAX_TEXT_LENGTH} characters.")
            cleaned.append(value.strip())
        return cleaned


class PredictionResponse(BaseModel):
    label: Literal["spam", "ham"]
    is_spam: bool
    confidence: float


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


@app.get("/health", tags=["Operations"])
def health(request: Request) -> dict[str, str]:
    model_loaded = getattr(request.app.state, "model", None) is not None
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {"status": "ok", "model": "loaded"}


def predict_one(model, text: str) -> PredictionResponse:
    label = str(model.predict([text])[0]).lower()
    probabilities = model.predict_proba([text])[0]
    classes = [str(item).lower() for item in model.classes_]
    confidence = float(probabilities[classes.index(label)])

    return PredictionResponse(
        label=label,
        is_spam=(label == "spam"),
        confidence=round(confidence, 6),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    model = request.app.state.model
    return predict_one(model, payload.text)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(
    payload: BatchPredictionRequest, request: Request
) -> BatchPredictionResponse:
    model = request.app.state.model
    return BatchPredictionResponse(
        predictions=[predict_one(model, text) for text in payload.texts]
    )
