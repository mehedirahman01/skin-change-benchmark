import numpy as np

from skin_change_benchmark.real_spot import _make_current


def test_real_spot_transform_targets_are_independent_of_alignment_methods():
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    spot = np.array([45.0, 35.0], dtype=np.float32)
    center = np.array([50.0, 40.0], dtype=np.float32)
    _, lighting_target = _make_current(image, spot, "lighting_only", 0, center)
    _, shifted_target = _make_current(image, spot, "global_shift", 0, center)
    assert np.allclose(lighting_target, spot)
    assert np.allclose(shifted_target, spot + [5.0, -3.0])


def test_real_spot_smooth_target_is_not_the_reference_spot():
    image = np.zeros((120, 140, 3), dtype=np.uint8)
    spot = np.array([65.0, 55.0], dtype=np.float32)
    center = np.array([70.0, 60.0], dtype=np.float32)
    _, target = _make_current(image, spot, "smooth_local_distortion", 0, center)
    assert np.linalg.norm(target - spot) > 1.0
