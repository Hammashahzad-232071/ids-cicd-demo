"""Automatic Information-Gain threshold selection via cross-validated elbow detection."""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold


def compute_information_gain(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Compute Information Gain (in bits) on training features and sort descending."""
    scores_nats = mutual_info_classif(X_train, y_train, random_state=random_state)
    scores_bits = scores_nats / np.log(2.0)
    ranked = sorted(
        zip(X_train.columns.tolist(), scores_bits.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {"rank": idx, "feature": feat, "ig_bits": round(float(score), 6)}
        for idx, (feat, score) in enumerate(ranked, start=1)
    ]


def build_candidate_ks(n_features: int) -> list[int]:
    """Build an ascending list of candidate feature counts up to n_features."""
    if n_features <= 12:
        return list(range(1, n_features + 1))
    anchors = [2, 4, 6, 8, 10, 12, 15, 18, 22, 26, 30, 35, 42, 52, 65, n_features]
    return sorted({k for k in anchors if 1 <= k <= n_features})


def find_elbow_index(
    ks: Sequence[int],
    scores: Sequence[float],
    tolerance: float = 0.005,
) -> int:
    """Locate the elbow index using Kneedle chord distance with a plateau safeguard."""
    if len(ks) != len(scores) or not ks:
        raise ValueError("ks and scores must be non-empty sequences of equal length")
    if len(ks) == 1:
        return 0

    x = np.asarray(ks, dtype=np.float64)
    y = np.asarray(scores, dtype=np.float64)
    s_min, s_max = float(y.min()), float(y.max())
    if s_max - s_min < 1e-9:
        return 0

    x_norm = (x - x[0]) / max(float(x[-1] - x[0]), 1.0)
    y_norm = (y - s_min) / (s_max - s_min)
    kneedle_idx = int(np.argmax(y_norm - x_norm))

    if float(y[kneedle_idx]) >= s_max - tolerance:
        return kneedle_idx

    for idx, val in enumerate(y):
        if float(val) >= s_max - tolerance:
            return max(idx, kneedle_idx)
    return kneedle_idx


def auto_select_features_by_ig_elbow(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    make_estimator: Callable[[], Any],
    cv: int = 3,
    ks: Sequence[int] | None = None,
    metric: str = "combined",
    tolerance: float = 0.005,
    random_state: int = 42,
) -> dict[str, Any]:
    """Rank features by IG and choose the optimal feature count at the CV elbow."""
    ranking = compute_information_gain(X_train, y_train, random_state=random_state)
    ordered_features = [row["feature"] for row in ranking]
    candidate_ks = sorted(set(ks)) if ks is not None else build_candidate_ks(len(ordered_features))
    candidate_ks = [k for k in candidate_ks if 1 <= k <= len(ordered_features)]
    if not candidate_ks:
        raise ValueError("No valid candidate feature counts for X_train")

    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    splits = list(splitter.split(X_train, y_train))

    curve: list[dict[str, Any]] = []
    for k in candidate_ks:
        cols = ordered_features[:k]
        accs: list[float] = []
        f1s: list[float] = []
        t0 = time.perf_counter()
        for tr_idx, va_idx in splits:
            est = make_estimator()
            est.fit(X_train.iloc[tr_idx][cols], y_train.iloc[tr_idx])
            preds = est.predict(X_train.iloc[va_idx][cols])
            accs.append(float(accuracy_score(y_train.iloc[va_idx], preds)))
            f1s.append(float(f1_score(y_train.iloc[va_idx], preds, average="macro", zero_division=0)))
        elapsed = time.perf_counter() - t0

        mean_acc = float(np.mean(accs))
        mean_f1 = float(np.mean(f1s))
        combined = 0.5 * mean_acc + 0.5 * mean_f1
        curve.append(
            {
                "k": int(k),
                "ig_threshold_bits": float(ranking[k - 1]["ig_bits"]),
                "cv_accuracy": round(mean_acc, 6),
                "cv_macro_f1": round(mean_f1, 6),
                "combined_score": round(combined, 6),
                "fit_time_s": round(elapsed, 3),
            }
        )

    metric_key = {
        "combined": "combined_score",
        "accuracy": "cv_accuracy",
        "macro_f1": "cv_macro_f1",
    }.get(metric, "combined_score")

    elbow_idx = find_elbow_index(
        [pt["k"] for pt in curve],
        [pt[metric_key] for pt in curve],
        tolerance=tolerance,
    )
    chosen = curve[elbow_idx]
    selected_features = ordered_features[: chosen["k"]]

    return {
        "method": "auto_ig_kneedle_elbow",
        "selection_metric": metric_key,
        "optimal_k": chosen["k"],
        "learned_ig_threshold_bits": chosen["ig_threshold_bits"],
        "selected_features": selected_features,
        "paper_baseline": {"ig_threshold_bits": 0.4, "feature_count": 22},
        "elbow_point": chosen,
        "curve": curve,
        "ig_ranking": ranking,
    }
