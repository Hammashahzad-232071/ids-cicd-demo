import json
import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import app
from backend.explainer import explain_prediction
from backend.feature_selection import auto_select_features_by_ig_elbow, find_elbow_index


def test_tree_path_explanation_is_additive():
    bundle = joblib.load(ROOT / "backend" / "models" / "model_bundle.joblib")
    pipe, schema = bundle["pipeline"], bundle["schema"]
    row = pd.read_csv(ROOT / "data" / "sample_inputs.csv")[schema["features"]]

    res = explain_prediction(pipe, row, schema["features"], top_k=5)
    exp = res["explanation"]

    assert res["prediction"] == "DoS Hulk"
    assert res["is_attack"] is True
    assert len(exp["top_features"]) == min(5, len(schema["features"]))

    mags = [item["abs_contribution"] for item in exp["top_features"]]
    assert mags == sorted(mags, reverse=True)

    reconstructed = exp["baseline_probability"] + sum(
        item["contribution"] for item in exp["all_features"]
    )
    assert abs(reconstructed - exp["predicted_probability"]) < 1e-4


def test_flask_predict_and_analysis_endpoints():
    bundle = joblib.load(ROOT / "backend" / "models" / "model_bundle.joblib")
    expected_n = len(bundle["schema"]["features"])
    payload = json.loads((ROOT / "backend" / "test_payload.json").read_text(encoding="utf-8"))
    client = app.test_client()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json()["n_features"] == expected_n

    pred = client.post("/predict", json=payload)
    assert pred.status_code == 200
    body = pred.get_json()
    assert body["prediction"] == "DoS Hulk"
    assert len(body["explanation"]["top_features"]) == min(5, expected_n)

    analysis = client.get("/analysis")
    assert analysis.status_code == 200
    info = analysis.get_json()
    assert info["n_features"] == expected_n
    assert len(info["global_feature_profile"]) == expected_n
    rf_top = min(info["global_feature_profile"], key=lambda r: r["rf_rank"])
    assert rf_top["rf_rank"] == 1
    if info["ig_elbow_report"] is not None:
        assert info["ig_elbow_report"]["optimal_k"] == expected_n


def test_web_model_export_matches_bundle():
    web = json.loads((ROOT / "frontend" / "public" / "model-web.json").read_text(encoding="utf-8"))
    bundle = joblib.load(ROOT / "backend" / "models" / "model_bundle.joblib")
    assert web["features"] == bundle["schema"]["features"]
    assert web["classes"] == bundle["schema"]["classes"]
    assert len(web["trees"]) == 60


def test_find_elbow_index_behaviors():
    # Sharp elbow at k=8 (index 2)
    assert find_elbow_index([2, 4, 8, 12, 16, 22], [0.65, 0.88, 0.99, 0.992, 0.993, 0.994]) == 2
    # Flat curve picks smallest k
    assert find_elbow_index([4, 10, 20], [0.95, 0.95, 0.95]) == 0
    # Late climb respects tolerance safeguard
    idx = find_elbow_index([2, 4, 8, 12, 16], [0.60, 0.72, 0.84, 0.985, 0.99])
    assert idx >= 3


def test_auto_ig_elbow_prunes_noise_features():
    X_arr, y_arr = make_classification(
        n_samples=360,
        n_features=12,
        n_informative=4,
        n_redundant=2,
        n_classes=3,
        random_state=42,
    )
    cols = [f"f_{i}" for i in range(12)]
    X_df = pd.DataFrame(X_arr, columns=cols)
    y_ser = pd.Series(y_arr)

    report = auto_select_features_by_ig_elbow(
        X_df,
        y_ser,
        make_estimator=lambda: RandomForestClassifier(n_estimators=25, random_state=42),
        cv=3,
        ks=[2, 4, 6, 8, 12],
    )
    assert report["optimal_k"] < 12
    assert report["learned_ig_threshold_bits"] > 0.0
    assert len(report["selected_features"]) == report["optimal_k"]
    assert len(report["curve"]) == 5
