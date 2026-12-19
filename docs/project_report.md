# MLOps Capstone Technical Report

## Overview
End-to-end deep learning pipeline with data preprocessing, model training, FastAPI serving, drift monitoring, tests, and Docker/Kubernetes deployment configs.

## Pipeline & Architecture
- **Data:** Raw files in `data/raw/`, processed arrays in `data/processed/`.
- **Model & Training:** Keras neural network with `EarlyStopping` and `ModelCheckpoint` (`artifacts/best_model.keras`).
- **Serving:** FastAPI endpoints (`/health`, `/predict`, `/batch_predict`, `/metrics`) with Pydantic validation and error handling.
- **Monitoring:** Population Stability Index (PSI) in `src/monitoring/drift.py`.