
import sys
import time
from pathlib import Path

# Add the repository root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.train import train_and_benchmark

app = FastAPI(
    title="Multilingual Sentiment Classification API",
    description="Sentiment prediction API",
    version="1.0.0",
)

MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.joblib"


def load_model():
    """Load the trained model, training it if it does not exist."""
    if not MODEL_PATH.exists():
        train_and_benchmark()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file was not created: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


model = load_model()


class ReviewIn(BaseModel):
    text: str = Field(min_length=2, description="Text to analyse")


class PredictionOut(BaseModel):
    label: str
    latency_ms: float


@app.get("/")
def home():
    return {
        "message": "Multilingual Sentiment Classification API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


@app.post("/predict", response_model=PredictionOut)
def predict(payload: ReviewIn):
    start_time = time.perf_counter()

    label = str(model.predict([payload.text])[0])

    latency_ms = round(
        (time.perf_counter() - start_time) * 1000,
        3,
    )

    return PredictionOut(
        label=label,
        latency_ms=latency_ms,
    )
