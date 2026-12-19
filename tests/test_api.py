from fastapi.testclient import TestClient
from src.api.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert "status" in response.json()


def test_predict_and_metrics():
    with TestClient(app) as client:
        payload = {"features": [0.1, -0.5, 1.2, 0.0]}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert "prediction" in body
        assert "predicted_class" in body["prediction"]

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert metrics_res.json()["requests_total"] >= 1


def test_invalid_feature_count():
    with TestClient(app) as client:
        response = client.post("/predict", json={"features": [0.1, 0.2]})
        assert response.status_code == 400