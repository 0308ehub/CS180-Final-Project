import numpy as np

from tcm.common import load_config
from tcm.filters import stage_a_rules
from tcm.quality import shape_features


def test_stage_a_rules_accept_centered_large_single_box_and_reject_edge():
    cfg = load_config("config.yaml")
    row = {"boxes": [[20, 20, 40, 40]], "species": "Fox", "width": 100, "height": 100}
    edge = {**row, "boxes": [[1, 20, 40, 40]]}

    accepted = stage_a_rules(row, cfg, "ena24")
    rejected = stage_a_rules(edge, cfg, "ena24")

    assert all(accepted.values())
    assert rejected["away_from_edges"] is False


def test_quality_shape_features_detect_components_fill_and_flat_bottom():
    cfg = load_config("config.yaml")
    mask = np.zeros((20, 20), np.uint8)
    mask[5:15, 4:16] = 1
    mask[0, 0] = 1

    features = shape_features(mask, [0, 0, 20, 20], cfg)

    assert features["largest_cc_frac"] == 120 / 121
    assert features["fill_frac"] == 121 / 400
    assert features["flat_bottom_score"] == 0.75
