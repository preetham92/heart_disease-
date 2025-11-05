# backend.py
# Minimal FastAPI backend for Heart Disease classification
# Uses saved artifacts: best_heart_disease_model.pkl and scaler.pkl
# Endpoints:
#   - GET  /health
#   - GET  /columns
#   - GET  /metrics          (optional; only if metrics.json exists)
#   - POST /predict          {features: {...}, threshold: 0.5}

import os
import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --------------------- Config ---------------------
TARGET_COL = "heart_disease"
ARTIFACTS_DIR = "artifacts"

MODEL_CANDIDATES = [
    os.path.join(ARTIFACTS_DIR, "best_heart_disease_model.pkl"),
    "best_heart_disease_model.pkl",
    os.path.join(ARTIFACTS_DIR, "model.pkl"),
    "model.pkl",
]
SCALER_CANDIDATES = [
    os.path.join(ARTIFACTS_DIR, "scaler.pkl"),
    "scaler.pkl",
]
FEATURE_COLS_PATH = os.path.join(ARTIFACTS_DIR, "feature_columns.json")  # optional
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "metrics.json")               # optional

# --------------------- Helpers ---------------------
def first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        if os.path.exists(p):
            return p
    return None

def load_json(path: str) -> Optional[Any]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

@lru_cache(maxsize=1)
def get_artifacts() -> Dict[str, Any]:
    model_path = first_existing(MODEL_CANDIDATES)
    scaler_path = first_existing(SCALER_CANDIDATES)

    model = joblib.load(model_path) if model_path else None
    scaler = joblib.load(scaler_path) if scaler_path else None

    # Feature columns: prefer feature_columns.json, else scaler.feature_names_in_
    feature_cols = load_json(FEATURE_COLS_PATH)
    if feature_cols is None and scaler is not None and hasattr(scaler, "feature_names_in_"):
        feature_cols = [str(x) for x in scaler.feature_names_in_.tolist()]

    # Defaults: use scaler.mean_ if available
    numeric_defaults = {}
    if scaler is not None and hasattr(scaler, "mean_") and feature_cols is not None:
        means = scaler.mean_
        if len(means) == len(feature_cols):
            numeric_defaults = {c: float(m) for c, m in zip(feature_cols, means)}

    metrics = load_json(METRICS_PATH) or {}

    return {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "numeric_defaults": numeric_defaults,
        "metrics": metrics,
    }

def preprocess_for_inference(features: Dict[str, Any]) -> pd.DataFrame:
    art = get_artifacts()
    model, scaler, feature_cols = art["model"], art["scaler"], art["feature_cols"]
    if model is None or scaler is None or feature_cols is None:
        raise ValueError("Artifacts not found. Ensure model/scaler exist and feature names are available.")

    # Fill missing with defaults if available, else 0.0
    defaults = art.get("numeric_defaults", {})
    row = {}
    for c in feature_cols:
        val = features.get(c, defaults.get(c, 0.0))
        try:
            row[c] = float(val)
        except Exception:
            row[c] = defaults.get(c, 0.0)
    df = pd.DataFrame([row], columns=feature_cols)
    return df

# --------------------- FastAPI App ---------------------
api = FastAPI(
    title="Heart Disease Classifier API",
    version="1.0.0",
    description="Prediction-only API using saved model and scaler.",
)
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

class PredictRequest(BaseModel):
    features: Dict[str, Any]
    threshold: Optional[float] = 0.5

@api.get("/health")
def health():
    art = get_artifacts()
    return {
        "status": "ok",
        "model_loaded": art["model"] is not None,
        "scaler_loaded": art["scaler"] is not None,
        "n_features": len(art["feature_cols"]) if art["feature_cols"] else 0,
    }

@api.get("/columns")
def columns():
    art = get_artifacts()
    if art["feature_cols"] is None:
        raise HTTPException(status_code=400, detail=(
            "Feature columns not found. Provide artifacts/feature_columns.json "
            "or use a scaler fitted on a pandas DataFrame so feature_names_in_ is available."
        ))
    return {
        "feature_columns": art["feature_cols"],
        "numeric_defaults": art.get("numeric_defaults", {}),
    }

@api.get("/metrics")
def metrics():
    return {"metrics": get_artifacts().get("metrics", {})}

@api.post("/predict")
def predict(req: PredictRequest):
    art = get_artifacts()
    model, scaler = art["model"], art["scaler"]
    if model is None or scaler is None or art["feature_cols"] is None:
        raise HTTPException(status_code=400, detail="Artifacts not loaded. Ensure model, scaler, and feature names exist.")

    try:
        X = preprocess_for_inference(req.features)
        X_scaled = scaler.transform(X)
        # Probability and class
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(X_scaled)[0][1])
        else:
            # Fallback if model lacks predict_proba
            pred_raw = model.decision_function(X_scaled) if hasattr(model, "decision_function") else model.predict(X_scaled)
            # Sigmoid-like fallback (not calibrated) if decision_function exists
            if hasattr(model, "decision_function"):
                proba = float(1 / (1 + np.exp(-pred_raw)) if np.isscalar(pred_raw) else 1 / (1 + np.exp(-pred_raw[0])))
            else:
                proba = float(pred_raw if np.isscalar(pred_raw) else pred_raw[0])
        threshold = req.threshold if req.threshold is not None else 0.5
        pred = int(proba >= threshold)
        return {"probability": proba, "prediction": pred, "threshold": threshold}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))