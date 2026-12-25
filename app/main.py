import time
from pathlib import Path
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.train import train_and_benchmark

app = FastAPI(title="Sentiment Classification API", version="1.0.0")
MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model.joblib"

if not MODEL_PATH.exists():
    train_and_benchmark()
model = joblib.load(MODEL_PATH)

class ReviewIn(BaseModel):
    text: str = Field(min_length=2)

class PredictionOut(BaseModel):
    label: str
    latency_ms: float

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionOut)
def predict(payload: ReviewIn):
    t0 = time.perf_counter()
    label = str(model.predict([payload.text])[0])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return PredictionOut(label=label, latency_ms=latency_ms)
