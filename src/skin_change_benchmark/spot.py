"""Synthetic spot-localisation experiment.

The experiment uses face landmarks as geometry, not as spot annotations.  A
spot is created at a fixed barycentric position in a cheek triangle and its
target is produced by an independent transform of the point itself.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .muct import SIMILARITY_LANDMARK_INDICES, load_landmarks

TRIANGLE_INDICES = (39, 48, 59)
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480
SPOT_RADIUS = 4.0


def _apply_affine(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.transform(points[None].astype(np.float32), matrix.astype(np.float32))[0]


def _inside(point: np.ndarray, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> bool:
    return bool(0 <= point[0] < width and 0 <= point[1] < height)


def _barycentric(point: np.ndarray, triangle: np.ndarray) -> tuple[np.ndarray | None, str]:
    a, b, c = triangle
    matrix = np.array([[a[0] - c[0], b[0] - c[0]], [a[1] - c[1], b[1] - c[1]]], dtype=np.float64)
    det = float(np.linalg.det(matrix))
    if abs(det) < 1e-6:
        return None, "degenerate_reference_triangle"
    u, v = np.linalg.solve(matrix, point.astype(np.float64) - c)
    weights = np.array([u, v, 1.0 - u - v], dtype=np.float64)
    if np.any(weights < -1e-6) or np.any(weights > 1.0 + 1e-6):
        return None, "spot_outside_reference_triangle"
    return weights, "ok"


def local_triangle_predict(reference_points: np.ndarray, current_points: np.ndarray, spot_reference: np.ndarray, image_shape: tuple[int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH), triangle_indices: tuple[int, int, int] = TRIANGLE_INDICES) -> tuple[np.ndarray | None, str]:
    """Map a reference spot by barycentric coordinates into current landmarks."""
    ids = list(triangle_indices)
    if not (np.all(np.any(reference_points[ids] != 0, axis=1)) and np.all(np.any(current_points[ids] != 0, axis=1))):
        return None, "missing_triangle_landmarks"
    ref_tri, cur_tri = reference_points[ids], current_points[ids]
    ref_u, ref_v = ref_tri[1] - ref_tri[0], ref_tri[2] - ref_tri[0]
    cur_u, cur_v = cur_tri[1] - cur_tri[0], cur_tri[2] - cur_tri[0]
    ref_cross = float(ref_u[0] * ref_v[1] - ref_u[1] * ref_v[0])
    cur_cross = float(cur_u[0] * cur_v[1] - cur_u[1] * cur_v[0])
    if abs(ref_cross) < 1e-6 or abs(cur_cross) < 1e-6:
        return None, "degenerate_triangle"
    if ref_cross * cur_cross < 0:
        return None, "flipped_triangle"
    weights, status = _barycentric(spot_reference, ref_tri)
    if weights is None:
        return None, status
    prediction = (weights[:, None] * cur_tri).sum(axis=0).astype(np.float32)
    if not _inside(prediction, image_shape[1], image_shape[0]):
        return None, "prediction_outside_image"
    return prediction, "ok"


def whole_face_predict(reference_points: np.ndarray, current_points: np.ndarray, spot_reference: np.ndarray, image_shape: tuple[int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH), anchor_indices: tuple[int, ...] = SIMILARITY_LANDMARK_INDICES) -> tuple[np.ndarray | None, str]:
    """Predict with the existing whole-face landmark similarity transform."""
    ids = list(anchor_indices)
    if not (np.all(np.any(reference_points[ids] != 0, axis=1)) and np.all(np.any(current_points[ids] != 0, axis=1))):
        return None, "missing_whole_face_landmarks"
    # This is the same anchor set and transform family as muct._fit_alignment,
    # expressed in reference -> current direction for point prediction.
    matrix, _ = cv2.estimateAffinePartial2D(reference_points[ids], current_points[ids], method=cv2.LMEDS, refineIters=10)
    if matrix is None:
        return None, "whole_face_fit_failed"
    prediction = _apply_affine(spot_reference[None, :], matrix)[0]
    if not _inside(prediction, image_shape[1], image_shape[0]):
        return None, "prediction_outside_image"
    return prediction, "ok"


def _smooth_local(points: np.ndarray, center: np.ndarray, amplitude: np.ndarray, sigma: float) -> np.ndarray:
    delta = points - center
    bump = np.exp(-0.5 * np.sum(delta * delta, axis=1) / (sigma * sigma))[:, None]
    return points + bump * amplitude


def _transform_case(points: np.ndarray, spot: np.ndarray, kind: str, index: int) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    if kind == "global_shift":
        matrix = np.float32([[1, 0, 7 + index % 3], [0, 1, -5 + index % 2]])
        return _apply_affine(points, matrix), _apply_affine(spot[None], matrix)[0]
    if kind == "global_rotation_scale":
        matrix = cv2.getRotationMatrix2D(tuple(center), -5.0 + index % 3, 0.96 + 0.01 * (index % 4)).astype(np.float32)
        matrix[:, 2] += np.array([3.0, -2.0], dtype=np.float32)
        return _apply_affine(points, matrix), _apply_affine(spot[None], matrix)[0]
    if kind == "smooth_local_distortion":
        # Independently defined nonlinear field; target spot uses this direct
        # field, never the triangle algorithm under test.
        amplitude = np.array([18.0 + index % 3, -13.0 + (index % 2)], dtype=np.float32)
        return _smooth_local(points, spot, amplitude, 52.0), _smooth_local(spot[None], spot, amplitude, 52.0)[0]
    raise ValueError(kind)


def _summary(rows: list[dict[str, Any]], method: str, transform: str) -> dict[str, Any]:
    selected = [r for r in rows if r["method"] == method and r["transform"] == transform]
    errors = [r["error_px"] for r in selected if r["predicted"]]
    return {
        "method": method, "transform": transform, "examples": len(selected),
        "predictions": len(errors), "abstentions": len(selected) - len(errors),
        "median_error_px": float(np.median(errors)) if errors else None,
        "p90_error_px": float(np.percentile(errors, 90)) if errors else None,
        "median_error_relative_to_radius": float(np.median(errors) / SPOT_RADIUS) if errors else None,
        "p90_error_relative_to_radius": float(np.percentile(errors, 90) / SPOT_RADIUS) if errors else None,
    }


def run_spot_benchmark(muct_root: Path, output: Path, examples_per_transform: int = 24) -> dict[str, Any]:
    landmarks = load_landmarks(muct_root / "muct-landmarks" / "muct76-opencv.csv")
    base = landmarks[sorted(landmarks)[0]].copy()
    # Three fixed interior points make the synthetic test exercise multiple
    # positions while the triangle and all face geometry remain unchanged.
    triangle = base[list(TRIANGLE_INDICES)]
    weights_list = (np.array([.20, .45, .35]), np.array([.35, .35, .30]), np.array([.25, .50, .25]))
    rows: list[dict[str, Any]] = []
    kinds = ("global_shift", "global_rotation_scale", "smooth_local_distortion")
    for kind in kinds:
        for i in range(examples_per_transform):
            weights = weights_list[i % len(weights_list)]
            spot = (weights[:, None] * triangle).sum(axis=0).astype(np.float32)
            current, target = _transform_case(base, spot, kind, i)
            for method, predictor in (("whole_face", whole_face_predict), ("local_triangle", local_triangle_predict)):
                prediction, status = predictor(base, current, spot)
                error = float(np.linalg.norm(prediction - target)) if prediction is not None else None
                rows.append({"transform": kind, "example": i, "method": method, "predicted": prediction is not None, "status": status, "target_x": float(target[0]), "target_y": float(target[1]), "prediction_x": float(prediction[0]) if prediction is not None else None, "prediction_y": float(prediction[1]) if prediction is not None else None, "error_px": error, "spot_radius_px": SPOT_RADIUS})
    output.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), output / "spot_scores.parquet")
    summaries = [_summary(rows, method, kind) for kind in kinds for method in ("whole_face", "local_triangle")]
    report = {"experiment": "synthetic_spot_alignment", "synthetic_only": True, "base_landmark_source": "MUCT muct76-opencv.csv geometry only", "triangle_indices": list(TRIANGLE_INDICES), "whole_face_anchor_indices": list(SIMILARITY_LANDMARK_INDICES), "spot_radius_px": SPOT_RADIUS, "image_shape": [IMAGE_HEIGHT, IMAGE_WIDTH], "summaries": summaries, "rows": len(rows)}
    (output / "spot_report.json").write_text(json.dumps(report, indent=2))
    (output / "spot_checks.json").write_text(json.dumps({"rows": len(rows), "methods": ["whole_face", "local_triangle"], "transforms": list(kinds)}, indent=2))
    return report
