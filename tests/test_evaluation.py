import numpy as np

from tcm.common import load_config
from tcm.evaluation import clopper_pearson, perturb_mask, wilson_interval


def test_perturbation_remains_binary_square_mask():
    cfg = load_config("config.yaml")
    mask = np.zeros((128, 128), np.uint8)
    mask[20:110, 45:80] = 1

    output = perturb_mask(mask, np.random.default_rng(3), cfg)

    assert output.shape == (128, 128)
    assert output.dtype == np.uint8
    assert set(np.unique(output)) <= {0, 1}


def test_confidence_intervals_match_known_half_success_case():
    wilson = wilson_interval(5, 10)
    exact = clopper_pearson(5, 10)

    assert np.allclose(wilson, (0.2366, 0.7634), atol=1e-3)
    assert np.allclose(exact, (0.1871, 0.8129), atol=1e-3)
