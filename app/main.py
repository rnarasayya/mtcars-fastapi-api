import logging
import pathlib
from contextlib import asynccontextmanager
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = pathlib.Path(__file__).parent.parent / "models" / "model.pkl"

model: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    try:
        model = joblib.load(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        model = None
    yield


app = FastAPI(lifespan=lifespan)


class PredictRequest(BaseModel):
    wt: float
    hp: float


class PredictResponse(BaseModel):
    predicted_mpg: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    logger.info("Predict request: wt=%.4f, hp=%.4f", request.wt, request.hp)
    if model is None:
        logger.error("Predict called but model is not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded")
    predicted_mpg: float = float(model.predict([[request.wt, request.hp]])[0])
    return PredictResponse(predicted_mpg=predicted_mpg)
