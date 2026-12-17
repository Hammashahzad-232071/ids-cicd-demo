"""Export the trained RandomForest bundle to compact JSON for browser-side inference + XAI."""

from __future__ import annotations

import json
from pathlib import Path
import joblib


def export_bundle_to_web_json(bundle_path: Path, output_path: Path) -> Path:
    """Serialize StandardScaler + 60-tree RandomForest + global profile for GitHub Pages."""
    bundle = joblib.load(bundle_path)
    pipe = bundle["pipeline"]
    schema = bundle["schema"]
    scaler = pipe.named_steps.get("scaler")
    rf = pipe[-1]

    trees = []
    for est in rf.estimators_:
        t = est.tree_
        trees.append(
            {
                "f": t.feature.tolist(),
                "t": [round(float(x), 7) for x in t.threshold],
                "l": t.children_left.tolist(),
                "r": t.children_right.tolist(),
                "v": [[round(float(p), 5) for p in row[0]] for row in t.value],
            }
        )

    elbow_path = bundle_path.parent / "ig_elbow_report.json"
    elbow_report = (
        json.loads(elbow_path.read_text(encoding="utf-8")) if elbow_path.exists() else None
    )

    payload = {
        "features": schema["features"],
        "classes": [str(c) for c in rf.classes_],
        "test_accuracy": bundle.get("test_accuracy"),
        "selection_mode": bundle.get("selection_mode", "paper_ig_gt_0.4_22_features"),
        "rf_importances": [round(float(x), 6) for x in rf.feature_importances_],
        "mean": [round(float(x), 7) for x in scaler.mean_] if scaler is not None else None,
        "scale": [round(float(x), 7) for x in scaler.scale_] if scaler is not None else None,
        "ig_elbow_report": elbow_report,
        "trees": trees,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = export_bundle_to_web_json(
        root / "backend" / "models" / "model_bundle.joblib",
        root / "frontend" / "public" / "model-web.json",
    )
    print(f"exported {out} ({out.stat().st_size / 1024:.1f} KB)")
