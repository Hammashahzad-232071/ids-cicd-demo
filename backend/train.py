"""Train RF with automatic Information-Gain elbow selection or the paper's 22 features."""

import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .feature_selection import auto_select_features_by_ig_elbow
    from .export_web_model import export_bundle_to_web_json
except ImportError:
    from feature_selection import auto_select_features_by_ig_elbow
    from export_web_model import export_bundle_to_web_json

ROOT = Path(__file__).resolve().parent.parent

# Paper Table 6, group ">0.4" (22 features), names from Table 5
PAPER_22_FEATURES = [
    "Packet Length Std",
    "Total Length of Bwd Packets",
    "Subflow Bwd Bytes",
    "Destination Port",
    "Packet Length Variance",
    "Bwd Packet Length Mean",
    "Avg Bwd Segment Size",
    "Bwd Packet Length Max",
    "Init_Win_bytes_backward",
    "Total Length of Fwd Packets",
    "Subflow Fwd Bytes",
    "Init_Win_bytes_forward",
    "Average Packet Size",
    "Packet Length Mean",
    "Max Packet Length",
    "Fwd Packet Length Max",
    "Flow IAT Max",
    "Bwd Header Length",
    "Flow Duration",
    "Fwd IAT Max",
    "Fwd Header Length",
    "Fwd IAT Total",
]


def make_rf_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=60,
                    n_jobs=-1,
                    random_state=42,
                    min_samples_leaf=2,
                ),
            ),
        ]
    )


def run_training(csv_path: Path, mode: str = "auto", cv: int = 3, metric: str = "combined") -> None:
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]

    if mode == "paper22":
        candidate_cols = PAPER_22_FEATURES
    else:
        candidate_cols = [
            c for c in df.columns if c != "Label" and pd.api.types.is_numeric_dtype(df[c])
        ]

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=candidate_cols + ["Label"])
    # Paper protocol: sample 20% of larger classes, then 70/30 stratified split
    parts = [g.sample(frac=0.2, random_state=42) if len(g) > 100 else g for _, g in df.groupby("Label")]
    df = pd.concat(parts)

    X_all = df[candidate_cols].astype(float)
    y = df["Label"]
    Xtr_all, Xte_all, ytr, yte = train_test_split(
        X_all, y, test_size=0.3, stratify=y, random_state=42
    )

    elbow_report = None
    if mode == "auto":
        if len(Xtr_all) > 30000:
            X_sel, _, y_sel, _ = train_test_split(
                Xtr_all, ytr, train_size=30000, stratify=ytr, random_state=42
            )
        else:
            X_sel, y_sel = Xtr_all, ytr
        elbow_report = auto_select_features_by_ig_elbow(
            X_sel, y_sel, make_estimator=make_rf_pipeline, cv=cv, metric=metric
        )
        elbow_report["elbow_sample_size"] = int(len(X_sel))
        features = elbow_report["selected_features"]
        selection_mode = f"auto_ig_elbow_{elbow_report['optimal_k']}_features"
        print(
            f"auto IG elbow: k={elbow_report['optimal_k']} "
            f"(learned threshold={elbow_report['learned_ig_threshold_bits']:.4f} bits vs paper 0.4)"
        )
    else:
        features = PAPER_22_FEATURES
        selection_mode = "paper_ig_gt_0.4_22_features"

    Xtr, Xte = Xtr_all[features], Xte_all[features]
    pipe = make_rf_pipeline()
    t0 = time.time()
    pipe.fit(Xtr, ytr)
    print(f"train {time.time() - t0:.1f}s")

    pred = pipe.predict(Xte)
    acc = accuracy_score(yte, pred)
    macro_f1 = f1_score(yte, pred, average="macro", zero_division=0)
    print(f"accuracy {acc:.4f}  macro_f1 {macro_f1:.4f}  (paper RF/22 feats: 0.9986)")
    print(classification_report(yte, pred, zero_division=0))

    schema = {
        "features": features,
        "classes": [str(c) for c in pipe.classes_],
        "ranges": {f: [float(X_all[f].min()), float(X_all[f].max())] for f in features},
    }
    models_dir = ROOT / "backend" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out = models_dir / "model_bundle.joblib"
    joblib.dump(
        {
            "pipeline": pipe,
            "schema": schema,
            "test_accuracy": float(acc),
            "test_macro_f1": float(macro_f1),
            "selection_mode": selection_mode,
        },
        out,
        compress=3,
    )
    print("saved", out, f"{out.stat().st_size / 1e6:.1f} MB")

    if elbow_report is not None:
        (models_dir / "ig_elbow_report.json").write_text(
            json.dumps(elbow_report, indent=2), encoding="utf-8"
        )

    export_bundle_to_web_json(out, ROOT / "frontend" / "public" / "model-web.json")

    attack_rows = Xte[yte == "DoS Hulk"] if (yte == "DoS Hulk").any() else Xte
    benign_rows = Xte[yte == "BENIGN"] if (yte == "BENIGN").any() else Xte
    row = attack_rows.iloc[[0]]
    row.to_csv(ROOT / "data" / "sample_inputs.csv", index=False)
    (ROOT / "backend" / "test_payload.json").write_text(
        json.dumps({k: float(v) for k, v in row.iloc[0].items()}, indent=2),
        encoding="utf-8",
    )
    (models_dir / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    samples = {
        "BENIGN": {k: float(v) for k, v in benign_rows.iloc[0].items()},
        "DoS Hulk": {k: float(v) for k, v in row.iloc[0].items()},
    }
    model_schema_ts = (
        f"export const FEATURES: string[] = {json.dumps(features, indent=2)};\n\n"
        f"export const SAMPLES: Record<string, Record<string, number>> = "
        f"{json.dumps(samples, indent=2)};\n"
    )
    (ROOT / "frontend" / "src" / "app" / "model-schema.ts").write_text(
        model_schema_ts, encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        default=str(ROOT / "data" / "Wednesday-workingHours_pcap_ISCX.csv"),
        help="Path to CICIDS-2017 CSV file",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "paper22"],
        default="auto",
        help="auto: automatic IG elbow selection; paper22: fixed 22-feature baseline",
    )
    parser.add_argument("--cv", type=int, default=3, help="Stratified CV folds for elbow sweep")
    parser.add_argument(
        "--metric",
        choices=["combined", "accuracy", "macro_f1"],
        default="combined",
        help="Metric used to locate the elbow point",
    )
    args = parser.parse_args()
    run_training(Path(args.csv), mode=args.mode, cv=args.cv, metric=args.metric)
