"""Exact tree-path feature attribution (Saabas/TreeSHAP-style) for Random Forest pipelines."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def _node_probs(tree: Any, node_idx: int) -> np.ndarray:
    """Return normalized class probabilities stored at a decision tree node."""
    vals = np.asarray(tree.value[node_idx, 0], dtype=np.float64)
    total = float(vals.sum())
    return vals / total if total > 0.0 else vals


def explain_prediction(
    pipeline: Any,
    row_df: pd.DataFrame,
    feature_names: list[str],
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute exact additive per-feature contributions for a single-row prediction.

    For every tree in the RandomForestClassifier, walks the sample's root-to-leaf
    decision path and attributes each change in class probability to the split
    feature at that node. Averaged across all trees:
        baseline_probability + sum(contributions) == predicted_probability.
    """
    ordered = row_df[feature_names]
    x_input = ordered
    if len(pipeline) > 1:
        x_input = pipeline[:-1].transform(ordered)

    rf = pipeline[-1]
    n_features = len(feature_names)
    n_classes = len(rf.classes_)
    n_trees = len(rf.estimators_)

    bias = np.zeros(n_classes, dtype=np.float64)
    contribs = np.zeros((n_features, n_classes), dtype=np.float64)

    for est in rf.estimators_:
        tree = est.tree_
        indicator = est.decision_path(x_input)
        path = indicator.indices[indicator.indptr[0] : indicator.indptr[1]]

        prev_probs = _node_probs(tree, int(path[0]))
        bias += prev_probs

        for parent, child in zip(path[:-1], path[1:]):
            feat_idx = int(tree.feature[int(parent)])
            child_probs = _node_probs(tree, int(child))
            if 0 <= feat_idx < n_features:
                contribs[feat_idx] += child_probs - prev_probs
            prev_probs = child_probs

    bias /= n_trees
    contribs /= n_trees

    proba = pipeline.predict_proba(ordered)[0]
    pred_idx = int(np.argmax(proba))
    pred_class = str(rf.classes_[pred_idx])

    pred_contribs = contribs[:, pred_idx]
    items = [
        {
            "feature": feat,
            "value": float(ordered.iloc[0][feat]),
            "contribution": round(float(pred_contribs[idx]), 6),
            "abs_contribution": round(float(abs(pred_contribs[idx])), 6),
            "direction": "supports" if pred_contribs[idx] >= 0 else "opposes",
        }
        for idx, feat in enumerate(feature_names)
    ]
    items.sort(key=lambda item: item["abs_contribution"], reverse=True)

    return {
        "prediction": pred_class,
        "confidence": round(float(proba[pred_idx]), 4),
        "is_attack": pred_class != "BENIGN",
        "probabilities": {
            str(cls): round(float(p), 4) for cls, p in zip(rf.classes_, proba)
        },
        "explanation": {
            "method": "Random Forest Tree-Path Attribution",
            "target_class": pred_class,
            "baseline_probability": round(float(bias[pred_idx]), 6),
            "predicted_probability": round(float(proba[pred_idx]), 6),
            "top_features": items[:top_k],
            "all_features": items,
        },
    }


def global_feature_profile(pipeline: Any, feature_names: list[str]) -> list[dict[str, Any]]:
    """Return global RF Gini feature importances paired with the paper's IG order."""
    rf = pipeline[-1]
    importances = getattr(rf, "feature_importances_", None)
    if importances is None:
        return []
    rows = [
        {
            "feature": feat,
            "ig_rank": idx + 1,
            "rf_importance": round(float(importances[idx]), 6),
        }
        for idx, feat in enumerate(feature_names)
    ]
    rf_sorted = sorted(rows, key=lambda r: r["rf_importance"], reverse=True)
    for rank, row in enumerate(rf_sorted, start=1):
        row["rf_rank"] = rank
    return rows
