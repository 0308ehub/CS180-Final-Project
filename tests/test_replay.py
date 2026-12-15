import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from consolidate import groups, medoids, similarities
from replay import evaluate, holds, scores


def test_group_cleanest_and_mirror():
    masks = np.zeros((3, 8, 8), np.uint8)
    masks[0, :3, :2] = 1
    masks[1] = np.fliplr(masks[0])
    masks[2, 5:] = 1
    sim = similarities(masks)
    np.testing.assert_array_equal(scores(masks, masks), sim)
    assert groups(sim, [0.6, 0.9, 0.7], 0.82) == {1: [0, 1], 2: [2]}
    assert 2 in medoids(sim, 2)


def test_hold_boundaries_and_missing_detections():
    masks = np.zeros((21, 8, 8), np.uint8)
    masks[:10, :2] = 1
    masks[11:, 4:] = 1
    assert holds(masks, 10) == [(0, 9), (11, 20)]
    result, _ = evaluate(np.array([[0, 0.8], [0.7, 0], [0, 0], [0.2, 0.5], [0.8, 0.1]]), [(0, 3)])
    assert result["switches"] == result["pairs"] == 1
    assert result["held"] == 3 and result["returned"] == 4


def test_damper_reports_displayed_overlap():
    values = np.array([[0.5, 0.49, 0.3], [0.49, 0.5, 0.3], [0.4, 0.6, 0.3]])
    metrics, trace = evaluate(values, [(0, 2)], 0.02)
    assert trace["index"].tolist() == [0, 0, 1]
    assert metrics["switches"] == 1 and metrics["shown_iou"] < metrics["top_iou"]


def test_batch_replay_agrees_with_database():
    from tcm.database import OutlineDatabase

    rng = np.random.default_rng(180)
    animals = rng.integers(0, 2, (15, 128, 128), dtype=np.uint8)
    queries = rng.integers(0, 2, (8, 128, 128), dtype=np.uint8)
    db = OutlineDatabase.__new__(OutlineDatabase)
    db.arrays = {"masks": animals, "masks_mirror": animals[:, :, ::-1]}
    expected = [
        np.maximum(db._similarities(q, "masks", "iou"), db._similarities(q, "masks_mirror", "iou"))
        for q in queries
    ]
    np.testing.assert_allclose(scores(queries, animals), expected, rtol=1e-6)
