"""Flask REST API for StudentScoreAI."""

from pathlib import Path
import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS


BACKEND_DIR = Path(__file__).resolve().parent
ROOT = BACKEND_DIR.parent
ARTIFACT_DIR = BACKEND_DIR / "artifacts"
LOCAL_DATA_PATH = BACKEND_DIR / "data" / "student-mat.csv"
DATA_PATH = LOCAL_DATA_PATH if LOCAL_DATA_PATH.exists() else ROOT / "data" / "student-mat.csv"
app = Flask(__name__)

configured_origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
allowed_origins = [origin.strip() for origin in configured_origins.split(",") if origin.strip()]
CORS(app, resources={r"/api/*": {"origins": allowed_origins}})


def load_metadata():
    path = ARTIFACT_DIR / "metadata.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def error(message, status=400):
    return jsonify({"error": message}), status


@app.get("/api/health")
def health():
    metadata = load_metadata()
    return jsonify({"status": "ok", "model_ready": metadata is not None})


@app.get("/api/summary")
def summary():
    metadata = load_metadata()
    if metadata is None:
        return error("Model artifacts are missing. Run python backend/train_model.py first.", 503)
    return jsonify(metadata)


@app.get("/api/model-comparison")
def model_comparison():
    metadata = load_metadata()
    if metadata is None:
        return error("Model artifacts are missing. Run python backend/train_model.py first.", 503)
    return jsonify({
        "selected_model": metadata["selected_model"],
        "selection_criterion": metadata["selection_criterion"],
        "models": metadata["model_comparison"],
    })


@app.get("/api/explainability")
def explainability():
    metadata = load_metadata()
    if metadata is None:
        return error("Model artifacts are missing. Run python backend/train_model.py first.", 503)
    return jsonify({
        "selected_model": metadata["selected_model"],
        "available": metadata["feature_importance_available"],
        "feature_importance": metadata["feature_importance"],
        "message": "Feature importance shows model associations, not proof of causation.",
    })


@app.get("/api/data")
def data_preview():
    metadata = load_metadata()
    if metadata is None:
        return error("Model artifacts are missing.", 503)
    data = pd.read_csv(DATA_PATH, sep=";")
    return jsonify({
        "columns": ["studytime", "failures", "absences", "Medu", "Fedu", "goout", "G3"],
        "rows": data[["studytime", "failures", "absences", "Medu", "Fedu", "goout", "G3"]].head(100).to_dict(orient="records"),
        "distribution": data["G3"].value_counts().sort_index().to_dict(),
    })


@app.post("/api/predict")
def predict():
    metadata = load_metadata()
    model_path = ARTIFACT_DIR / "model.joblib"
    if metadata is None or not model_path.exists():
        return error("Model artifacts are missing. Run python backend/train_model.py first.", 503)
    payload = request.get_json(silent=True) or {}
    missing = [feature for feature in metadata["features"] if feature not in payload]
    if missing:
        return error(f"Missing input fields: {', '.join(missing)}")
    try:
        row = {feature: payload[feature] for feature in metadata["features"]}
        frame = pd.DataFrame([row])
        value = float(joblib.load(model_path).predict(frame)[0])
    except (TypeError, ValueError) as exc:
        return error(f"Please provide valid values for every field: {exc}")
    return jsonify({"predicted_score": round(max(0, min(20, value)), 2), "scale": "0–20", "model": metadata["selected_model"]})


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )

