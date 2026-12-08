from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SHAPE_COLUMNS = [
    "largest_cc_frac",
    "fill_frac",
    "sam_score",
    "solidity",
    "flat_bottom_score",
    "straight_edge_score",
]


def combine_features(dino: np.ndarray, shape: np.ndarray, feature_set: str) -> np.ndarray:
    if feature_set == "dino+shape":
        return np.concatenate([dino, shape], axis=1)
    if feature_set == "dino":
        return dino
    if feature_set == "shape":
        return shape
    raise ValueError(f"unknown classifier feature set: {feature_set}")


def labeled_feature_matrix(
    labels: pd.DataFrame,
    tables: Mapping[str, pd.DataFrame],
    dino: Mapping[tuple[str, str], np.ndarray],
    feature_set: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    vectors = []
    targets = []
    datasets = []
    skipped = 0
    for row in labels.itertuples(index=False):
        dataset = str(row.dataset)
        frame_id = str(row.frame_id)
        table = tables.get(dataset)
        matches = table[table.frame_id.astype(str) == frame_id] if table is not None else []
        vector = dino.get((dataset, frame_id))
        if len(matches) != 1 or feature_set != "shape" and vector is None:
            skipped += 1
            continue
        shape = matches.iloc[0][SHAPE_COLUMNS].to_numpy(dtype=np.float32)[None]
        dino_row = np.empty((1, 0), np.float32) if vector is None else np.asarray(vector)[None]
        vectors.append(combine_features(dino_row, shape, feature_set)[0])
        targets.append(row.label == "clean")
        datasets.append(dataset)
    width = len(vectors[0]) if vectors else 0
    return np.asarray(vectors).reshape(-1, width), np.asarray(targets, dtype=int), np.asarray(datasets), skipped


def classifier_model(cfg: dict):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=cfg["quality"]["classifier_max_iter"],
            random_state=cfg["seed"],
        ),
    )


def train_and_report(
    features: np.ndarray,
    targets: np.ndarray,
    datasets: np.ndarray,
    skipped: int,
    cfg: dict,
):
    class_counts = np.bincount(targets, minlength=2)
    folds = min(cfg["quality"]["cv_folds"], int(class_counts.min()))
    splitter = StratifiedKFold(folds, shuffle=True, random_state=cfg["seed"])
    model = classifier_model(cfg)
    predictions = cross_val_predict(model, features, targets, cv=splitter)
    fold_scores = []
    for _, validation in splitter.split(features, targets):
        fold_scores.append(float(accuracy_score(targets[validation], predictions[validation])))
    report = classification_report(
        targets,
        predictions,
        labels=[0, 1],
        target_names=["bad", "clean"],
        output_dict=True,
        zero_division=0,
    )
    per_dataset = {
        name: float(accuracy_score(targets[datasets == name], predictions[datasets == name]))
        for name in sorted(set(datasets))
    }
    summary = {
        "n_labels": int(len(targets)),
        "n_labels_skipped_missing_features": int(skipped),
        "class_balance": {"bad": int(class_counts[0]), "clean": int(class_counts[1])},
        "cv_accuracy_mean": float(np.mean(fold_scores)),
        "cv_accuracy_std": float(np.std(fold_scores)),
        "per_class": {name: {key: report[name][key] for key in ("precision", "recall")} for name in ("bad", "clean")},
        "majority_baseline_accuracy": float(class_counts.max() / len(targets)),
        "per_dataset_cv_accuracy": per_dataset,
        "feature_set": cfg["quality"]["classifier_features"],
        "threshold": cfg["quality"]["classifier_prob_threshold"],
        "cv_folds": folds,
    }
    model.fit(features, targets)
    return model, summary
