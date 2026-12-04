import csv
from copy import deepcopy

import cv2
import numpy as np

from skin_change_benchmark.muct import _diagnostic_analysis, _fit_alignment, _mask_iou, _parse_name, build_pairs
from skin_change_benchmark.research import _warp_aligned


def test_muct_filename_parser():
    assert _parse_name(type("P", (), {"stem": "i123qa-mg", "name": "i123qa-mg.jpg"})()) == {
        "subject": "123", "lighting": "q", "camera": "a", "glasses": "g", "filename": "i123qa-mg.jpg"
    }


def test_pairing_is_same_subject_same_glasses_and_different_lighting(tmp_path):
    photo_dir = tmp_path / "jpg"; photo_dir.mkdir()
    names = ["i001qa-fn.jpg", "i001ra-fn.jpg", "i001sa-fn.jpg", "i001qa-fg.jpg", "i002qa-mn.jpg", "i002ra-mn.jpg"]
    for name in names: (photo_dir / name).touch()
    csv_path = tmp_path / "muct76-opencv.csv"
    fields = ["name", "tag"] + [item for i in range(76) for item in (f"x{i:02d}", f"y{i:02d}")]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for name in names:
            row = {field: "100" for field in fields}; row["name"] = name.removesuffix(".jpg"); row["tag"] = "0000"; writer.writerow(row)
    pairs = build_pairs(photo_dir, csv_path)
    assert len(pairs) == 4  # 3 pairs for i001/no-glasses and 1 for i002/no-glasses
    assert all(p["camera"] == "a" and p["subject_id"] in {"001", "002"} for p in pairs)
    assert all(p["glasses"] == "n" and p["lighting_a"] != p["lighting_b"] for p in pairs)


def test_alignment_mask_direction_improves_iou_only_in_correct_direction():
    reference = np.zeros((64, 64), dtype=np.uint8); reference[20:30, 20:30] = 1
    transform = np.float32([[1, 0, 4], [0, 1, 0]])
    current = cv2.warpAffine(reference, transform, (64, 64), flags=cv2.INTER_NEAREST)
    before = _mask_iou(reference, current)
    correct = _warp_aligned(current, transform, cv2.INTER_NEAREST)
    reversed_direction = _warp_aligned(current, np.float32([[1, 0, -4], [0, 1, 0]]), cv2.INTER_NEAREST)
    assert before is not None and _mask_iou(reference, correct) == 1.0
    assert _mask_iou(reference, correct) > before
    assert _mask_iou(reference, reversed_direction) < before


def test_diagnostic_analysis_does_not_mutate_scores_or_flags():
    rows = [{"scoreable": True, "cheek_iou_before": 0.3, "cheek_iou_after": 0.4, "ring_iou_before": 0.5, "ring_iou_after": 0.6, "contrast_score": 11.0, "lighting_score": 0.08, "lighting_a": "q", "lighting_b": "r", "flagged_contrast": True, "flagged_lighting_aware": True}]
    original = deepcopy(rows)
    _diagnostic_analysis(rows, {"contrast": 10.5, "lighting_aware": 0.07})
    assert rows == original


def test_landmark_similarity_fit_and_warp_direction():
    anchors = np.float32([[8, 8], [20, 10], [35, 9], [50, 12], [10, 25], [25, 30], [40, 27], [52, 40], [12, 50], [28, 48], [42, 52], [55, 55]])
    reference_points = np.zeros((76, 2), dtype=np.float32)
    reference_points[list((0, 4, 8, 12, 16, 21, 26, 27, 30, 33, 36, 45))] = anchors
    known_current_to_reference = np.float32([[1.08, -0.12, 5.0], [0.12, 1.08, -3.0]])
    reference_to_current = cv2.invertAffineTransform(known_current_to_reference)
    current_points = cv2.transform(reference_points[None, :, :], reference_to_current)[0]
    fitted, ok, _ = _fit_alignment(reference_points, current_points, "landmark_similarity")
    assert ok and fitted is not None
    assert np.allclose(fitted, known_current_to_reference, atol=1e-3)
    reference = np.zeros((64, 64), dtype=np.uint8); reference[22:34, 24:38] = 1
    current = cv2.warpAffine(reference, reference_to_current, (64, 64), flags=cv2.INTER_NEAREST)
    aligned = cv2.warpAffine(current, fitted, (64, 64), flags=cv2.INTER_NEAREST)
    reversed_direction = cv2.warpAffine(current, cv2.invertAffineTransform(fitted), (64, 64), flags=cv2.INTER_NEAREST)
    assert _mask_iou(reference, aligned) > _mask_iou(reference, current)
    assert _mask_iou(reference, aligned) > _mask_iou(reference, reversed_direction)
