import numpy as np
import pandas as pd

from tcm.database import OutlineDatabase


def test_search_finds_mirrored_item_and_returns_distinct_outlines():
    database = OutlineDatabase.__new__(OutlineDatabase)
    database.meta = pd.DataFrame([{"frame_id": "a"}, {"frame_id": "b"}])
    first = np.zeros((8, 8), np.uint8)
    first[1:6, 1:3] = 1
    second = np.zeros((8, 8), np.uint8)
    second[2:7, 2:6] = 1
    database.arrays = {"masks": np.stack([first, second]), "masks_mirror": np.stack([np.fliplr(first), np.fliplr(second)])}
    database.hu_stats = None

    results = database.search_descriptor(np.fliplr(first), "iou", 2)

    assert results[0].index == 0
    assert results[0].mirrored is True
    assert len({result.index for result in results}) == 2


def test_vectorized_search_matches_reference_for_non_ties():
    rng = np.random.default_rng(14)
    database = OutlineDatabase.__new__(OutlineDatabase)
    database.meta = pd.DataFrame({"frame_id": [str(index) for index in range(31)]})
    masks = rng.integers(0, 2, size=(31, 16, 16), dtype=np.uint8)
    database.arrays = {"masks": masks, "masks_mirror": np.flip(masks, axis=2)}
    database.hu_stats = None
    query = rng.integers(0, 2, size=(16, 16), dtype=np.uint8)
    normal = [np.logical_and(query, mask).sum() / np.logical_or(query, mask).sum() for mask in masks]
    mirror = [np.logical_and(query, mask).sum() / np.logical_or(query, mask).sum() for mask in np.flip(masks, axis=2)]
    expected = np.argsort(np.maximum(normal, mirror))[::-1][:7].tolist()

    actual = [result.index for result in database.search_descriptor(query, "iou", 7)]

    assert actual == expected
