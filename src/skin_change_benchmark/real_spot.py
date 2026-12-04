"""MediaPipe-on-MUCT benchmark with simulated spots and capture changes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .muct import _parse_name
from .spot import _inside, local_triangle_predict, whole_face_predict

# Chosen before looking at benchmark results. They form a broad image-left
# cheek triangle (lateral cheek, lower cheek near the mouth, upper cheek).
MEDIAPIPE_TRIANGLE = (234, 61, 132)
# Jaw/temple/eye/nose geometry anchors, deliberately excluding the cheek
# triangle and the synthetic spot. The same IDs feed both methods' inputs.
MEDIAPIPE_WHOLE_FACE_ANCHORS = (10, 54, 93, 127, 132, 234, 263, 323, 356, 454)
CONDITIONS = ("lighting_only", "global_shift", "global_rotation_scale", "smooth_local_distortion", "lighting_plus_global_shift", "lighting_plus_smooth_local_distortion")
SPOT_RADIUS = 5.0
SEED = 20261205


class FaceLandmarker:
    def __init__(self, model_path: Path):
        try:
            from mediapipe import Image, ImageFormat
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except Exception as exc:  # pragma: no cover - environment-specific
            raise RuntimeError(f"MediaPipe Face Landmarker import failed: {exc}") from exc
        self._Image, self._ImageFormat = Image, ImageFormat
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, rgb: np.ndarray) -> np.ndarray | None:
        result = self._landmarker.detect(self._Image(image_format=self._ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not result.face_landmarks:
            return None
        h, w = rgb.shape[:2]
        return np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=np.float32)

    def close(self) -> None:
        self._landmarker.close()


def _choose_images(muct_root: Path, subjects: int) -> list[dict[str, str]]:
    chosen: list[dict[str, str]] = []
    for path in sorted((muct_root / "jpg").glob("i*.jpg")):
        info = _parse_name(path)
        if not info or info["camera"] != "a" or info["lighting"] != "q" or info["glasses"] != "n":
            continue
        if any(x["subject"] == info["subject"] for x in chosen):
            continue
        chosen.append({"subject": info["subject"], "filename": path.name, "path": str(path)})
        if len(chosen) == subjects:
            break
    if len(chosen) < subjects:
        raise RuntimeError(f"Only found {len(chosen)} eligible camera-A q/no-glasses subjects; need {subjects}")
    return chosen


def _spot_overlay(rgb: np.ndarray, point: np.ndarray, radius: float) -> np.ndarray:
    result = rgb.copy()
    x, y = np.round(point).astype(int)
    x0, x1, y0, y1 = max(0, x - 2 * int(radius)), min(rgb.shape[1], x + 2 * int(radius) + 1), max(0, y - 2 * int(radius)), min(rgb.shape[0], y + 2 * int(radius) + 1)
    nearby = rgb[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
    color = np.clip(nearby * 0.58, 0, 255).astype(np.uint8).tolist()
    cv2.circle(result, (x, y), int(round(radius)), color, -1, lineType=cv2.LINE_AA)
    return result


def _lighting(rgb: np.ndarray, index: int) -> np.ndarray:
    result = rgb.astype(np.float32)
    result = result * (0.92 + 0.025 * (index % 4))
    cast = np.array([1.03, 0.99, 0.96] if index % 2 == 0 else [0.96, 1.00, 1.04], dtype=np.float32)
    return np.clip(result * cast, 0, 255).astype(np.uint8)


def _affine_for(condition: str, center: np.ndarray, index: int) -> np.ndarray | None:
    if condition in {"lighting_only"}:
        return None
    if "global_shift" in condition:
        return np.float32([[1, 0, 5 + index % 3], [0, 1, -3 + index % 2]])
    if "rotation_scale" in condition:
        matrix = cv2.getRotationMatrix2D(tuple(center), -4.0 + index % 3, 0.97 + .01 * (index % 3)).astype(np.float32)
        matrix[:, 2] += [3.0, -2.0]
        return matrix
    return None


def _smooth_displacement(points: np.ndarray, center: np.ndarray, index: int) -> np.ndarray:
    amplitude = np.array([13.0 + index % 3, -9.0 + index % 2], dtype=np.float32)
    delta = points - center
    bump = np.exp(-0.5 * np.sum(delta * delta, axis=1) / (75.0 * 75.0))[:, None]
    return bump * amplitude


def _make_current(image: np.ndarray, spot: np.ndarray, condition: str, index: int, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    transformed_spot = spot.copy()
    affine = _affine_for(condition, center, index)
    if affine is not None:
        current = cv2.warpAffine(image, affine, (image.shape[1], image.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        transformed_spot = cv2.transform(spot[None, None], affine)[0, 0]
    elif "smooth_local" in condition:
        h, w = image.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        coords = np.stack([xx.ravel(), yy.ravel()], axis=1)
        displacement = _smooth_displacement(coords, center, index)
        map_x = (coords[:, 0] - displacement[:, 0]).reshape(h, w)
        map_y = (coords[:, 1] - displacement[:, 1]).reshape(h, w)
        current = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        transformed_spot = spot + _smooth_displacement(spot[None], center, index)[0]
    else:
        current = image.copy()
    if condition in {"lighting_only", "lighting_plus_global_shift", "lighting_plus_smooth_local_distortion"}:
        current = _lighting(current, index)
    return current, transformed_spot


def _error(prediction: np.ndarray | None, target: np.ndarray) -> float | None:
    return float(np.linalg.norm(prediction - target)) if prediction is not None else None


def run_real_spot_benchmark(muct_root: Path, model_path: Path, output: Path, subjects: int = 30) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    images = _choose_images(muct_root, subjects)
    detector = FaceLandmarker(model_path)
    rows: list[dict[str, Any]] = []
    try:
        for subject_index, record in enumerate(images):
            reference = cv2.cvtColor(cv2.imread(record["path"]), cv2.COLOR_BGR2RGB)
            reference_landmarks = detector.detect(reference)
            weights = np.array([0.25, 0.45, 0.30], dtype=np.float32) + rng.normal(0, 0.015, 3).astype(np.float32)
            weights = np.clip(weights, 0.12, 0.70); weights /= weights.sum()
            ref_spot = (weights[:, None] * reference_landmarks[list(MEDIAPIPE_TRIANGLE)]).sum(axis=0) if reference_landmarks is not None else np.array([np.nan, np.nan], dtype=np.float32)
            spotted = _spot_overlay(reference, ref_spot, SPOT_RADIUS) if reference_landmarks is not None else reference
            face_center = reference_landmarks.mean(axis=0) if reference_landmarks is not None else np.array([320, 240], dtype=np.float32)
            for condition_index, condition in enumerate(CONDITIONS):
                current, target = _make_current(spotted, ref_spot, condition, subject_index + condition_index, face_center)
                current_landmarks = detector.detect(current)
                detections_ok = reference_landmarks is not None and current_landmarks is not None
                for method, predictor in (("whole_face", whole_face_predict), ("local_triangle", local_triangle_predict)):
                    if not detections_ok:
                        prediction, status = None, "face_detection_failed"
                    elif method == "whole_face":
                        prediction, status = predictor(reference_landmarks, current_landmarks, ref_spot, (reference.shape[0], reference.shape[1]), MEDIAPIPE_WHOLE_FACE_ANCHORS)
                    else:
                        prediction, status = predictor(reference_landmarks, current_landmarks, ref_spot, (reference.shape[0], reference.shape[1]), MEDIAPIPE_TRIANGLE)
                    rows.append({"subject_id": record["subject"], "reference_image": record["filename"], "condition": condition, "method": method, "seed": SEED, "reference_spot_x": float(ref_spot[0]), "reference_spot_y": float(ref_spot[1]), "target_x": float(target[0]), "target_y": float(target[1]), "face_detection_ok": detections_ok, "prediction_x": float(prediction[0]) if prediction is not None else None, "prediction_y": float(prediction[1]) if prediction is not None else None, "predicted": prediction is not None, "status": status, "error_px": _error(prediction, target), "error_relative_to_radius": _error(prediction, target) / SPOT_RADIUS if prediction is not None else None, "spot_radius_px": SPOT_RADIUS})
    finally:
        detector.close()
    output.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), output / "real_spot_scores.parquet")
    summaries = []
    for condition in CONDITIONS:
        for method in ("whole_face", "local_triangle"):
            subset = [r for r in rows if r["condition"] == condition and r["method"] == method]
            errors = [r["error_px"] for r in subset if r["predicted"]]
            both = [r for r in subset if r["face_detection_ok"] and r["status"] == "ok"]
            summaries.append({"condition": condition, "method": method, "inputs": len(subset), "face_detection_failures": sum(not r["face_detection_ok"] for r in subset), "mapping_abstentions": sum(r["face_detection_ok"] and not r["predicted"] for r in subset), "predictions": len(errors), "median_error_px": float(np.median(errors)) if errors else None, "p90_error_px": float(np.percentile(errors, 90)) if errors else None, "median_error_relative_to_radius": float(np.median(errors) / SPOT_RADIUS) if errors else None, "p90_error_relative_to_radius": float(np.percentile(errors, 90) / SPOT_RADIUS) if errors else None, "shared_scoreable": len(both)})
    report = {"experiment": "real_muct_photos_simulated_spots", "synthetic_spots": True, "real_photo_evaluation": True, "subjects": subjects, "seed": SEED, "selection_rule": "first 30 sorted camera-A q-lighting no-glasses files, one per subject", "conditions": list(CONDITIONS), "mediapipe_triangle": list(MEDIAPIPE_TRIANGLE), "mediapipe_whole_face_anchors": list(MEDIAPIPE_WHOLE_FACE_ANCHORS), "spot_radius_px": SPOT_RADIUS, "summaries": summaries, "rows": len(rows)}
    (output / "real_spot_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
