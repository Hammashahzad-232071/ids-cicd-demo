import json
import os
from pathlib import Path
import joblib, pandas as pd
from flask import Flask, jsonify, request

try:
    from .explainer import explain_prediction, global_feature_profile
except ImportError:  # executed directly via `python backend/app.py`
    from explainer import explain_prediction, global_feature_profile

MODELS_DIR = Path(__file__).parent / "models"
BUNDLE = MODELS_DIR / "model_bundle.joblib"
ELBOW_REPORT = MODELS_DIR / "ig_elbow_report.json"

bundle = joblib.load(BUNDLE)
pipe, schema = bundle["pipeline"], bundle["schema"]
FEATURES = schema["features"]

app = Flask(__name__)

@app.after_request
def cors(resp):  # allow Angular dev server / pages to call locally
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp

@app.get("/health")
def health():
    return jsonify(status="ok", n_features=len(FEATURES), classes=schema["classes"])

@app.get("/schema")
def get_schema():
    return jsonify(schema)

@app.get("/analysis")
def get_analysis():
    elbow = json.loads(ELBOW_REPORT.read_text(encoding="utf-8")) if ELBOW_REPORT.exists() else None
    return jsonify(
        test_accuracy=bundle.get("test_accuracy"),
        selection_mode=bundle.get("selection_mode", "paper_ig_gt_0.4_22_features"),
        n_features=len(FEATURES),
        classes=schema["classes"],
        global_feature_profile=global_feature_profile(pipe, FEATURES),
        ig_elbow_report=elbow,
    )

@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="JSON object body required"), 400
    missing = [f for f in FEATURES if f not in data]
    extra = [k for k in data if k not in FEATURES]
    if missing or extra:
        return jsonify(error="schema mismatch", missing=missing, unexpected=extra), 400
    try:
        row = pd.DataFrame([{f: float(data[f]) for f in FEATURES}])
    except (TypeError, ValueError):
        return jsonify(error="all feature values must be numeric"), 400
    return jsonify(explain_prediction(pipe, row, FEATURES, top_k=5))

if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    app.run(host=host, port=port, debug=False)
