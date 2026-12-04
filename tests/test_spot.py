import cv2
import numpy as np

from skin_change_benchmark.spot import TRIANGLE_INDICES, local_triangle_predict, whole_face_predict


def test_local_and_whole_face_map_known_similarity_transform_in_correct_direction():
    reference = np.zeros((76, 2), dtype=np.float32)
    reference[39], reference[48], reference[59] = [30, 30], [20, 50], [45, 55]
    anchors = [0, 4, 8, 12, 16, 21, 26, 27, 30, 33, 36, 45]
    for n, i in enumerate(anchors): reference[i] = [10 + n * 4, 8 + (n % 4) * 9]
    spot = np.array([30, 43], dtype=np.float32)
    ref_to_current = np.float32([[1.05, -0.08, 7], [0.08, 1.05, -4]])
    current = cv2.transform(reference[None], ref_to_current)[0]
    target = cv2.transform(spot[None, None], ref_to_current)[0, 0]
    local, local_status = local_triangle_predict(reference, current, spot)
    whole, whole_status = whole_face_predict(reference, current, spot)
    assert local_status == whole_status == "ok"
    assert np.linalg.norm(local - target) < 1e-3
    assert np.linalg.norm(whole - target) < 1e-2


def test_local_triangle_rejects_flip_and_degenerate_triangle():
    reference = np.zeros((76, 2), dtype=np.float32)
    reference[list(TRIANGLE_INDICES)] = [[10, 10], [10, 30], [30, 10]]
    spot = np.array([15, 15], dtype=np.float32)
    flipped = reference.copy(); flipped[list(TRIANGLE_INDICES)] = [[10, 10], [30, 10], [10, 30]]
    _, status = local_triangle_predict(reference, flipped, spot)
    assert status == "flipped_triangle"
    degenerate = reference.copy(); degenerate[48] = [10, 10]
    _, status = local_triangle_predict(reference, degenerate, spot)
    assert status == "degenerate_triangle"
