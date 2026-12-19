import numpy as np
from src.utils_logger import get_logger

logger = get_logger(__name__)


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    expected = np.asarray(expected, dtype=np.float64).ravel()
    actual = np.asarray(actual, dtype=np.float64).ravel()
    if expected.size == 0 or actual.size == 0:
        raise ValueError("expected and actual arrays must be non-empty")

    quantiles = np.linspace(0, 100, buckets + 1)
    cut_points = np.percentile(expected, quantiles)
    cut_points[0] = -np.inf
    cut_points[-1] = np.inf
    cut_points = np.unique(cut_points)

    exp_counts, _ = np.histogram(expected, bins=cut_points)
    act_counts, _ = np.histogram(actual, bins=cut_points)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, None)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    logger.info(f"Computed PSI drift score: {psi:.4f}")
    return round(psi, 4)


def drift_status(psi: float) -> str:
    if psi < 0.1:
        return "no_drift"
    if psi < 0.25:
        return "moderate_drift"
    return "significant_drift"