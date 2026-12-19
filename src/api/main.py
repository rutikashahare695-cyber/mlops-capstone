from contextlib import asynccontextmanager
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.inference.predictor import Predictor
from src.utils_logger import get_logger

logger = get_logger(__name__)

METRICS = {
    "requests_total": 0,
    "errors_total": 0,
    "total_latency_ms": 0.0,
}


class PredictRequest(BaseModel):
    features: list[float] = Field(..., min_length=1)


class BatchPredictRequest(BaseModel):
    instances: list[list[float]] = Field(..., min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = Predictor("artifacts/best_model.keras")
    except Exception as exc:
        logger.error(f"Failed to load model on startup: {exc}")
        app.state.predictor = None
    yield


app = FastAPI(title="MLOps Capstone Inference API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    model_loaded = getattr(app.state, "predictor", None) is not None and app.state.predictor.model is not None
    return {"status": "ok" if model_loaded else "degraded", "model_loaded": model_loaded}


@app.post("/predict")
def predict(payload: PredictRequest):
    start = time.perf_counter()
    METRICS["requests_total"] += 1
    try:
        if app.state.predictor is None:
            raise RuntimeError("Model unavailable")
        res = app.state.predictor.predict([payload.features])
        elapsed = (time.perf_counter() - start) * 1000
        METRICS["total_latency_ms"] += elapsed
        return {
            "model_version": res["model_version"],
            "latency_ms": round(elapsed, 2),
            "prediction": res["predictions"][0],
        }
    except ValueError as exc:
        METRICS["errors_total"] += 1
        logger.warning(f"Validation error in /predict: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        METRICS["errors_total"] += 1
        logger.error(f"Inference error in /predict: {exc}")
        raise HTTPException(status_code=500, detail="Internal prediction error") from exc


@app.post("/batch_predict")
def batch_predict(payload: BatchPredictRequest):
    start = time.perf_counter()
    METRICS["requests_total"] += 1
    try:
        if app.state.predictor is None:
            raise RuntimeError("Model unavailable")
        res = app.state.predictor.predict(payload.instances)
        elapsed = (time.perf_counter() - start) * 1000
        METRICS["total_latency_ms"] += elapsed
        return {
            "model_version": res["model_version"],
            "latency_ms": round(elapsed, 2),
            "predictions": res["predictions"],
        }
    except ValueError as exc:
        METRICS["errors_total"] += 1
        logger.warning(f"Validation error in /batch_predict: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        METRICS["errors_total"] += 1
        logger.error(f"Inference error in /batch_predict: {exc}")
        raise HTTPException(status_code=500, detail="Internal batch prediction error") from exc


@app.get("/metrics")
def metrics():
    total_reqs = METRICS["requests_total"]
    avg_latency = round(METRICS["total_latency_ms"] / total_reqs, 2) if total_reqs > 0 else 0.0
    error_rate = round((METRICS["errors_total"] / total_reqs) * 100, 2) if total_reqs > 0 else 0.0
    return {
        "requests_total": total_reqs,
        "errors_total": METRICS["errors_total"],
        "avg_latency_ms": avg_latency,
        "error_rate_percent": error_rate,
    }