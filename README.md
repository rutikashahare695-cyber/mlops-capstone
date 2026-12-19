# MLOps Capstone Project

End-to-end deep learning pipeline with structured logging, model training, FastAPI inference service, drift monitoring, automated tests, and Docker containerization.

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

Train Model
Bash
python -m src.training.train
Run API & Tests
Bash
uvicorn src.api.main:app --reload --port 8000
python -m pytest -v
Run with Docker
Bash
docker compose up --build -d

```

### 3. `docs/project_report.md`

```markdown
```
# Technical Documentation

## 1. Overview & Problem Statement
Built an end-to-end machine learning service with preprocessing, deep learning classification, REST API serving, monitoring, and containerization.

## 2. Architecture & Pipeline
- **Data & Preprocessing (`src/data_processing/`):** Loads raw data, cleans missing values, and prepares train/validation/test splits in `data/processed/`.
- **Model & Training (`src/models/`, `src/training/`):** TensorFlow/Keras neural network with `EarlyStopping` and `ModelCheckpoint`, saving best weights to `artifacts/best_model.keras`.
- **Inference & API (`src/inference/`, `src/api/`):** FastAPI service exposing `/health`, `/predict`, `/batch_predict`, and `/metrics` with Pydantic validation, error handling, and logging.
- **Monitoring (`src/monitoring/drift.py`):** Computes Population Stability Index (PSI) to detect distribution drift (`no_drift`, `moderate_drift`, `significant_drift`).

## 3. Scalability & Production Considerations
- Stateless FastAPI container scales horizontally behind a load balancer.
- Add Redis caching, batching, and model quantization (`float16`/`int8`) for lower latency under high traffic.
