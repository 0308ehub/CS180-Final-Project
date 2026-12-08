import numpy as np

from tcm.descriptors import hu_descriptor, normalize_mask, similarity


def test_normalize_mask_preserves_aspect_and_mirror_relation():
    mask = np.zeros((40, 60), np.uint8)
    mask[10:30, 5:45] = 1

    normalized = normalize_mask(mask, 128, 2)
    mirrored = normalize_mask(np.fliplr(mask), 128, 2)

    assert normalized.shape == (128, 128)
    assert normalized.dtype == np.uint8
    intersection = np.logical_and(mirrored, np.fliplr(normalized)).sum()
    union = np.logical_or(mirrored, np.fliplr(normalized)).sum()
    assert intersection / union > 0.98
    ys, xs = np.where(normalized)
    assert (xs.max() - xs.min()) > (ys.max() - ys.min())


def test_hu_descriptor_is_finite_and_repeatable():
    mask = np.zeros((32, 32), np.uint8)
    mask[5:25, 8:20] = 1

    first = hu_descriptor(mask, 1e-12)
    second = hu_descriptor(mask, 1e-12)

    assert first.shape == (7,)
    assert np.isfinite(first).all()
    assert np.array_equal(first, second)


def test_similarity_identical_is_best_and_iou_known_value():
    query = np.array([[1, 1], [0, 0]], np.uint8)
    other = np.array([[1, 0], [1, 0]], np.uint8)
    masks = np.stack([other, query])
    iou = similarity(query, masks, "iou")
    hu_db = np.array([[2.0, 2.0], [1.0, 1.0]], np.float32)
    stats = {"mean": np.zeros(2), "std": np.ones(2)}
    hu = similarity(np.ones(2), hu_db, "hu", stats)
    dino = similarity(np.array([1.0, 0.0]), np.array([[0.0, 1.0], [1.0, 0.0]]), "dino")

    assert np.isclose(iou[0], 1 / 3)
    assert iou[1] == 1.0
    assert np.argmax(hu) == 1
    assert np.argmax(dino) == 1
