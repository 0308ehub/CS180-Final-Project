import numpy as np
import pandas as pd

from tcm.common import load_config
from tcm.quality_classifier import SHAPE_COLUMNS
from tcm.quality_classifier import labeled_feature_matrix, train_and_report


def test_pooled_classifier_uses_two_datasets_and_separable_labels():
    cfg = load_config("config.yaml")
    cfg["quality"]["cv_folds"] = 2
    labels = []
    tables = {}
    vectors = {}
    for dataset in ("first", "second"):
        rows = []
        for index in range(8):
            clean = index >= 4
            frame_id = f"{dataset}-{index}"
            labels.append({"dataset": dataset, "frame_id": frame_id, "label": "clean" if clean else "bad"})
            value = 1.0 if clean else -1.0
            rows.append({"frame_id": frame_id, **dict.fromkeys(SHAPE_COLUMNS, value)})
            vectors[(dataset, frame_id)] = np.full(4, value, np.float32)
        tables[dataset] = pd.DataFrame(rows)
    features, targets, datasets, skipped = labeled_feature_matrix(
        pd.DataFrame(labels), tables, vectors, "dino+shape"
    )

    _, report = train_and_report(features, targets, datasets, skipped, cfg)

    assert report["n_labels"] == 16
    assert report["n_labels_skipped_missing_features"] == 0
    assert report["cv_accuracy_mean"] == 1.0
    assert report["per_dataset_cv_accuracy"] == {"first": 1.0, "second": 1.0}
