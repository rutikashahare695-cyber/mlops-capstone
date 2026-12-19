from pathlib import Path
import time
import numpy as np
from tensorflow.keras.models import load_model
from src.utils_logger import get_logger

logger = get_logger(__name__)


class Predictor:
    def __init__(self, model_path: str = "artifacts/best_model.keras", model_version: str = "1.0.0"):
        self.model_path = Path(model_path)
        self.model_version = model_version
        self.model = None
        self.load()

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
        self.model = load_model(self.model_path)
        logger.info(f"Loaded model from {self.model_path} (version={self.model_version})")

    def predict(self, features: list[list[float]]) -> dict:
        if self.model is None:
            raise RuntimeError("Model is not loaded")

        start = time.perf_counter()
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError("features must be a 2D list of numbers")

        expected_dim = self.model.input_shape[-1]
        if expected_dim is not None and arr.shape[1] != expected_dim:
            raise ValueError(f"Expected {expected_dim} features per row, got {arr.shape[1]}")

        probs = self.model.predict(arr, verbose=0)
        pred_indices = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        results = [
            {
                "predicted_class": int(idx),
                "confidence": round(float(conf), 4),
                "probabilities": [round(float(p), 4) for p in row_probs],
            }
            for idx, conf, row_probs in zip(pred_indices, confidences, probs)
        ]

        return {
            "model_version": self.model_version,
            "latency_ms": latency_ms,
            "predictions": results,
        }