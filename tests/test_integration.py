from pathlib import Path

import numpy as np
import pytest

from tcm.matcher import match_image


@pytest.mark.skipif(not Path("data/runs/dev500/ena24/outlines/meta.parquet").exists(), reason="dev500 absent")
def test_match_image_runs_against_dev500(monkeypatch):
    image = np.full((240, 160, 3), 255, np.uint8)
    mask = np.zeros((240, 160), np.uint8)
    mask[30:210, 60:100] = 1
    monkeypatch.setattr("tcm.matcher.person_mask", lambda rgb, cfg: (mask, "synthetic"))

    result = match_image(image, "iou", run="dev500")

    assert result["method"] == "synthetic"
    assert len(result["matches"]) == 3
