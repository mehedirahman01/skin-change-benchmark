from __future__ import annotations

import csv
import json
import re
import tarfile
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .benchmark import SIZE, _write_rows
from .research import _estimate_alignment, _warp_aligned

FILENAME_RE = re.compile(r"^i(?P<subject>\d{3})(?P<lighting>[q-z])(?P<camera>[a-e])-[fm](?P<glasses>[ng])$")
CHEEK_INDICES = (39, 41, 48, 59)  # image-left, inner cheek between lower eye and mouth
# Chosen before evaluation: jaw, brow, nose, and outer-eye anchors are stable
# face geometry and are outside the cheek/ring masks used for scoring.
SIMILARITY_LANDMARK_INDICES = (0, 4, 8, 12, 16, 21, 26, 27, 30, 33, 36, 45)
MIN_GROUP_SIZE_FOR_BREAKDOWN = 5


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float | None:
    first_bool = first.astype(bool); second_bool = second.astype(bool)
    union = np.logical_or(first_bool, second_bool).sum()
    if union == 0:
        return None
    return float(np.logical_and(first_bool, second_bool).sum() / union)


def extract_archives(raw_dir: Path) -> dict[str, str]:
    raw_dir = raw_dir.resolve()
    photo_archive = raw_dir / "muct-a-jpg-v1.tar.gz"
    landmark_archive = raw_dir / "muct-landmarks-v1.tar.gz"
    if not photo_archive.is_file() or not landmark_archive.is_file():
        raise FileNotFoundError("Expected muct-a-jpg-v1.tar.gz and muct-landmarks-v1.tar.gz in " + str(raw_dir))
    jpg_dir = raw_dir / "jpg"
    landmark_dir = raw_dir / "muct-landmarks"
    if not jpg_dir.is_dir():
        with tarfile.open(photo_archive, "r:gz") as archive:
            archive.extractall(raw_dir, filter="data")
    if not landmark_dir.is_dir():
        with tarfile.open(landmark_archive, "r:gz") as archive:
            archive.extractall(raw_dir, filter="data")
    return {"photo_dir": str(jpg_dir), "landmark_csv": str(landmark_dir / "muct76-opencv.csv")}


def _parse_name(path: Path) -> dict[str, str] | None:
    match = FILENAME_RE.match(path.stem)
    if match is None:
        return None
    return {**match.groupdict(), "filename": path.name}


def load_landmarks(csv_path: Path) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            points = np.array([[float(row[f"x{i:02d}"]), float(row[f"y{i:02d}"])] for i in range(76)], dtype=np.float32)
            name = row["name"]
            if not name.lower().endswith(".jpg"):
                name += ".jpg"
            result[name] = points
    return result


def build_pairs(photo_dir: Path, landmark_csv: Path) -> list[dict[str, Any]]:
    landmarks = load_landmarks(landmark_csv)
    records = []
    for path in sorted(photo_dir.glob("i*.jpg")):
        info = _parse_name(path)
        if info and path.name in landmarks and info["camera"] == "a":
            records.append({**info, "path": str(path.resolve()), "landmark_count": int(np.count_nonzero(np.any(landmarks[path.name] != 0, axis=1)))})
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault((record["subject"], record["glasses"]), []).append(record)
    pairs = []
    for (subject, glasses), group in sorted(groups.items()):
        by_light = {r["lighting"]: r for r in group}
        for left, right in combinations(sorted(by_light), 2):
            a, b = by_light[left], by_light[right]
            pairs.append({
                "pair_id": f"muct-{subject}-{glasses}-{left}-{right}-a",
                "subject_id": subject, "glasses": glasses, "camera": "a",
                "lighting_a": left, "lighting_b": right,
                "image_a": a["filename"], "image_b": b["filename"],
                "path_a": a["path"], "path_b": b["path"],
                "landmark_count_a": a["landmark_count"], "landmark_count_b": b["landmark_count"],
            })
    return pairs


def _crop(image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    valid = np.any(points != 0, axis=1)
    if valid.sum() < 60:
        return None
    xy = points[valid]
    x0, y0 = xy.min(axis=0); x1, y1 = xy.max(axis=0)
    side = max(float(x1 - x0), float(y1 - y0)) * 1.18
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = cx - side / 2, cy - side / 2
    right, bottom = left + side, top + side
    h, w = image.shape[:2]
    if left < 0 or top < 0 or right > w or bottom > h:
        return None
    crop = image[int(round(top)):int(round(bottom)), int(round(left)):int(round(right))]
    scale_x = SIZE / crop.shape[1]; scale_y = SIZE / crop.shape[0]
    resized = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mapped = points.copy()
    mapped[:, 0] = (mapped[:, 0] - left) * scale_x
    mapped[:, 1] = (mapped[:, 1] - top) * scale_y
    hull = cv2.convexHull(mapped[valid].astype(np.float32)).reshape(-1, 2)
    return resized, mapped, hull


def _region_mask(points: np.ndarray, hull: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    valid = bool(np.all(np.any(points[list(CHEEK_INDICES)] != 0, axis=1))) if points.ndim == 2 else False
    if not valid:
        return np.zeros((SIZE, SIZE), np.uint8), np.zeros((SIZE, SIZE), np.uint8), False
    polygon = points[list(CHEEK_INDICES)].astype(np.float32)
    region = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(region, [np.round(polygon).astype(np.int32)], 1)
    face = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillConvexPoly(face, np.round(hull).astype(np.int32), 1)
    # Nearby reference is a dilated cheek neighborhood restricted to the face hull.
    dilated = cv2.dilate(region, np.ones((9, 9), np.uint8), iterations=1)
    ring = ((dilated > 0) & (region == 0) & (face > 0)).astype(np.uint8)
    center = tuple(np.mean(polygon, axis=0).tolist())
    on_face = cv2.pointPolygonTest(hull.astype(np.float32), center, False) >= 0
    return region, ring, bool(region.sum() >= 20 and ring.sum() >= 20 and on_face)


def _region_stats(image: np.ndarray, region: np.ndarray, ring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mark = image[region.astype(bool)].astype(np.float32).reshape(-1, 3).mean(axis=0)
    nearby = image[ring.astype(bool)].astype(np.float32).reshape(-1, 3).mean(axis=0)
    return mark, nearby


def _warp_for_method(image: np.ndarray, warp: np.ndarray, method: str, interpolation: int, mask: bool = False) -> np.ndarray:
    if method == "ecc":
        flags = cv2.WARP_INVERSE_MAP | interpolation
    else:
        flags = interpolation
    border_mode = cv2.BORDER_CONSTANT if mask else (cv2.BORDER_REFLECT_101 if method == "ecc" else cv2.BORDER_CONSTANT)
    border_value = 0 if mask or method != "ecc" else 0
    return cv2.warpAffine(image, warp, (SIZE, SIZE), flags=flags, borderMode=border_mode, borderValue=border_value)


def _fit_alignment(points_a: np.ndarray, points_b: np.ndarray, method: str) -> tuple[np.ndarray | None, bool, str]:
    if method == "ecc":
        # Image arrays are passed by the caller; this branch is handled there.
        raise ValueError("ECC alignment requires image arrays")
    indices = list(SIMILARITY_LANDMARK_INDICES)
    if not (np.all(np.any(points_a[indices] != 0, axis=1)) and np.all(np.any(points_b[indices] != 0, axis=1))):
        return None, False, "missing_similarity_landmarks"
    # estimateAffinePartial2D constrains the fit to rotation, uniform scale, and translation.
    warp, _ = cv2.estimateAffinePartial2D(points_b[indices], points_a[indices], method=cv2.LMEDS, refineIters=10)
    return warp.astype(np.float32) if warp is not None else None, warp is not None, "landmark_similarity"


def _score_pair_with_alignment(pair: dict[str, Any], landmarks: dict[str, np.ndarray], method: str) -> dict[str, Any]:
    image_a = cv2.cvtColor(cv2.imread(pair["path_a"]), cv2.COLOR_BGR2RGB)
    image_b = cv2.cvtColor(cv2.imread(pair["path_b"]), cv2.COLOR_BGR2RGB)
    crop_a = _crop(image_a, landmarks[pair["image_a"]]); crop_b = _crop(image_b, landmarks[pair["image_b"]])
    base = {**pair, "alignment_method": method, "crop_size": SIZE, "preprocessing": "landmark_square_crop_1.18x_bbox_resize_64"}
    if crop_a is None or crop_b is None:
        return {**base, "scoreable": False, "region_valid_a": False, "region_valid_b": False, "contrast_score": None, "lighting_score": None, "alignment_score": None, "alignment_warp": None, "cheek_iou_before": None, "ring_iou_before": None, "cheek_iou_after": None, "ring_iou_after": None, "valid_source_region_pixels": 0, "valid_source_ring_pixels": 0}
    ref, points_a, hull_a = crop_a; cur, points_b, hull_b = crop_b
    region_a, ring_a, valid_a = _region_mask(points_a, hull_a); region_b, ring_b, valid_b = _region_mask(points_b, hull_b)
    if method == "ecc":
        warp, aligned_ok = _estimate_alignment(ref, cur)
        direction = "existing_ecc_WARP_INVERSE_MAP_current_to_reference_sampling"
    else:
        warp, aligned_ok, direction = _fit_alignment(points_a, points_b, method)
    alignment_warp = warp.reshape(-1).astype(float).tolist() if warp is not None else None
    diagnostic_base = {"alignment_warp": alignment_warp, "alignment_direction": direction, "cheek_iou_before": _mask_iou(region_a, region_b) if valid_a and valid_b else None, "ring_iou_before": _mask_iou(ring_a, ring_b) if valid_a and valid_b else None, "cheek_iou_after": None, "ring_iou_after": None, "valid_source_region_pixels": 0, "valid_source_ring_pixels": 0}
    if not valid_a or not valid_b or not aligned_ok or warp is None:
        return {**base, **diagnostic_base, "scoreable": False, "region_valid_a": valid_a, "region_valid_b": valid_b, "contrast_score": None, "lighting_score": None, "alignment_score": aligned_ok}
    aligned = _warp_for_method(cur, warp, method, cv2.INTER_LINEAR)
    aligned_region_b = _warp_for_method(region_b, warp, method, cv2.INTER_NEAREST, mask=True)
    aligned_ring_b = _warp_for_method(ring_b, warp, method, cv2.INTER_NEAREST, mask=True)
    valid_source = _warp_for_method(np.ones((SIZE, SIZE), np.uint8), warp, method, cv2.INTER_NEAREST, mask=True) > 0
    score_region = (region_a > 0) & valid_source
    score_ring = (ring_a > 0) & valid_source
    diagnostic_base["valid_source_region_pixels"] = int(score_region.sum()); diagnostic_base["valid_source_ring_pixels"] = int(score_ring.sum())
    diagnostic_base["cheek_iou_after"] = _mask_iou(region_a, aligned_region_b) if valid_a and valid_b else None
    diagnostic_base["ring_iou_after"] = _mask_iou(ring_a, aligned_ring_b) if valid_a and valid_b else None
    if score_region.sum() < 20 or score_ring.sum() < 20:
        return {**base, **diagnostic_base, "scoreable": False, "region_valid_a": valid_a, "region_valid_b": valid_b, "contrast_score": None, "lighting_score": None, "alignment_score": aligned_ok}
    ref_mark, ref_ring = _region_stats(ref, score_region.astype(np.uint8), score_ring.astype(np.uint8)); cur_mark, cur_ring = _region_stats(aligned, score_region.astype(np.uint8), score_ring.astype(np.uint8))
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY); cur_gray = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
    old = abs((ref_gray[score_ring].mean() - ref_gray[score_region].mean()) - (cur_gray[score_ring].mean() - cur_gray[score_region].mean()))
    ref_relative = (ref_ring - ref_mark) / np.maximum(ref_ring, 1.0); cur_relative = (cur_ring - cur_mark) / np.maximum(cur_ring, 1.0)
    lighting = float(np.mean(np.abs(ref_relative - cur_relative)))
    return {**base, **diagnostic_base, "scoreable": True, "region_valid_a": valid_a, "region_valid_b": valid_b, "contrast_score": float(old), "lighting_score": lighting, "alignment_score": aligned_ok, "region_pixels": int(region_a.sum()), "ring_pixels": int(ring_a.sum())}


def score_pair(pair: dict[str, Any], landmarks: dict[str, np.ndarray]) -> dict[str, Any]:
    return _score_pair_with_alignment(pair, landmarks, "ecc")


def _metrics(rows: list[dict[str, Any]], method: str, threshold: float) -> dict[str, Any]:
    key = "contrast_score" if method == "contrast" else "lighting_score"
    scored = [r for r in rows if r["scoreable"] and r[key] is not None]
    flagged = sum(r[key] > threshold for r in scored)
    return {"pairs": len(rows), "scoreable_pairs": len(scored), "abstentions": len(rows) - len(scored), "coverage_all": len(scored) / len(rows) if rows else 0.0, "flagged_changes": flagged, "mean_score": float(np.mean([r[key] for r in scored])) if scored else None, "median_score": float(np.median([r[key] for r in scored])) if scored else None}


def _overlap_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cheek_before = [r["cheek_iou_before"] for r in rows if r["cheek_iou_before"] is not None]
    cheek_after = [r["cheek_iou_after"] for r in rows if r["cheek_iou_after"] is not None]
    ring_before = [r["ring_iou_before"] for r in rows if r["ring_iou_before"] is not None]
    ring_after = [r["ring_iou_after"] for r in rows if r["ring_iou_after"] is not None]
    return {
        "pairs": len(rows), "cheek_pairs_with_iou": len(cheek_after), "ring_pairs_with_iou": len(ring_after),
        "cheek_before_mean": float(np.mean(cheek_before)) if cheek_before else None, "cheek_after_mean": float(np.mean(cheek_after)) if cheek_after else None,
        "cheek_before_median": float(np.median(cheek_before)) if cheek_before else None, "cheek_after_median": float(np.median(cheek_after)) if cheek_after else None,
        "cheek_delta_mean": float(np.mean(np.asarray(cheek_after) - np.asarray(cheek_before))) if cheek_after and len(cheek_after) == len(cheek_before) else None,
        "cheek_improved_pairs": sum(a > b for a, b in zip(cheek_after, cheek_before)),
        "ring_before_mean": float(np.mean(ring_before)) if ring_before else None, "ring_after_mean": float(np.mean(ring_after)) if ring_after else None,
        "ring_before_median": float(np.median(ring_before)) if ring_before else None, "ring_after_median": float(np.median(ring_after)) if ring_after else None,
        "ring_delta_mean": float(np.mean(np.asarray(ring_after) - np.asarray(ring_before))) if ring_after and len(ring_after) == len(ring_before) else None,
        "ring_improved_pairs": sum(a > b for a, b in zip(ring_after, ring_before)),
    }


def _flag_group(rows: list[dict[str, Any]], method: str, threshold: float) -> dict[str, Any]:
    key = "contrast_score" if method == "contrast" else "lighting_score"
    scored = [r for r in rows if r["scoreable"] and r[key] is not None]
    flagged = sum(r[key] > threshold for r in scored)
    return {"pairs": len(rows), "scoreable_pairs": len(scored), "flagged_changes": flagged, "flag_rate": flagged / len(scored) if scored else None}


def _diagnostic_analysis(rows: list[dict[str, Any]], frozen: dict[str, float]) -> dict[str, Any]:
    valid = [r for r in rows if r["scoreable"] and r["cheek_iou_after"] is not None]
    post_values = [r["cheek_iou_after"] for r in valid]
    median_iou = float(np.median(post_values)) if post_values else None
    lower = [r for r in valid if r["cheek_iou_after"] <= median_iou] if median_iou is not None else []
    higher = [r for r in valid if r["cheek_iou_after"] > median_iou] if median_iou is not None else []
    groups = {"lower_or_equal_post_cheek_iou": lower, "higher_post_cheek_iou": higher}
    group_report = {name: {"post_cheek_iou_boundary": median_iou, "overlap": _overlap_summary(group), "contrast": _flag_group(group, "contrast", frozen["contrast"]), "lighting_aware": _flag_group(group, "lighting_aware", frozen["lighting_aware"])} for name, group in groups.items()}
    lighting_report = {}
    lighting_groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        lighting_groups.setdefault(f"{row['lighting_a']}-{row['lighting_b']}", []).append(row)
    for name, group in sorted(lighting_groups.items()):
        if len(group) >= MIN_GROUP_SIZE_FOR_BREAKDOWN:
            valid_group = [r for r in group if r in valid]
            lighting_report[name] = {"pairs": len(group), "overlap": _overlap_summary(valid_group), "contrast": _flag_group(valid_group, "contrast", frozen["contrast"]), "lighting_aware": _flag_group(valid_group, "lighting_aware", frozen["lighting_aware"])}
    return {"scored_pairs_with_valid_overlap": len(valid), "post_cheek_iou_median_split": median_iou, "split_is_descriptive_not_a_rejection_threshold": True, "overall_overlap": _overlap_summary(valid), "by_overlap_group": group_report, "by_lighting_pair": lighting_report}


def run_muct_diagnostic(raw_dir: Path, output: Path, synthetic_report: Path) -> dict[str, Any]:
    baseline = run_muct(raw_dir, output, synthetic_report)
    output = output.resolve()
    rows = pq.read_table(output / "muct_scores.parquet").to_pylist()
    _write_rows(output / "muct_diagnostic_scores.parquet", rows)
    frozen = baseline["synthetic_thresholds_frozen"]
    expected = {"pairs": 674, "scoreable_pairs": 672, "contrast_flags": 124, "lighting_aware_flags": 289}
    observed = {"pairs": baseline["pairs"], "scoreable_pairs": baseline["scoreable_pairs"], "contrast_flags": baseline["methods"]["contrast"]["flagged_changes"], "lighting_aware_flags": baseline["methods"]["lighting_aware"]["flagged_changes"]}
    report = {"dataset": "MUCT", "camera": "a", "baseline_reproduction": {"expected": expected, "observed": observed, "matches_expected": observed == expected}, "frozen_thresholds": frozen, "alignment_transform": "OpenCV ECC 2x3 warp from existing scorer; current mask warped with WARP_INVERSE_MAP + INTER_NEAREST, reference mask unchanged", "diagnostic": _diagnostic_analysis(rows, frozen), "flags_and_scores_unchanged": True, "interpretation": "Descriptive association only: pairs are repeated within subjects, and overlap association does not establish that alignment caused a flag."}
    (output / "muct_diagnostic_report.json").write_text(json.dumps(report, indent=2) + "\n")
    con = duckdb.connect(str(output / "muct_diagnostic_checks.duckdb")); con.execute("CREATE OR REPLACE TABLE scores AS SELECT * FROM read_parquet(?)", [str(output / "muct_diagnostic_scores.parquet")])
    checks = {"rows": con.execute("SELECT COUNT(*) FROM scores").fetchone()[0], "alignment_failures": con.execute("SELECT COUNT(*) FROM scores WHERE NOT alignment_score").fetchone()[0], "invalid_cheek_masks": con.execute("SELECT COUNT(*) FROM scores WHERE NOT region_valid_a OR NOT region_valid_b").fetchone()[0], "null_iou_after": con.execute("SELECT COUNT(*) FROM scores WHERE cheek_iou_after IS NULL OR ring_iou_after IS NULL").fetchone()[0]}
    (output / "muct_diagnostic_checks.json").write_text(json.dumps(checks, indent=2) + "\n"); con.close(); return report | {"checks": checks}


def _comparison_method_metrics(rows: list[dict[str, Any]], method: str, threshold: float) -> dict[str, Any]:
    key = "contrast_score" if method == "contrast" else "lighting_score"
    scored = [r for r in rows if r["scoreable"] and r[key] is not None]
    flags = sum(r[key] > threshold for r in scored)
    return {"pairs": len(rows), "scoreable_pairs": len(scored), "abstentions": len(rows) - len(scored), "coverage_all": len(scored) / len(rows) if rows else 0.0, "flagged_changes": flags, "mean_score": float(np.mean([r[key] for r in scored])) if scored else None, "median_score": float(np.median([r[key] for r in scored])) if scored else None}


def run_muct_comparison(raw_dir: Path, output: Path, synthetic_report: Path) -> dict[str, Any]:
    ecc_report = run_muct(raw_dir, output, synthetic_report, alignment_method="ecc", artifact_prefix="muct")
    similarity_report = run_muct(raw_dir, output, synthetic_report, alignment_method="landmark_similarity", artifact_prefix="muct_similarity")
    output = output.resolve()
    ecc_rows = pq.read_table(output / "muct_scores.parquet").to_pylist(); similarity_rows = pq.read_table(output / "muct_similarity_scores.parquet").to_pylist()
    ecc_by_id = {r["pair_id"]: r for r in ecc_rows}; sim_by_id = {r["pair_id"]: r for r in similarity_rows}
    pair_ids = sorted(set(ecc_by_id) & set(sim_by_id)); joined = []
    for pair_id in pair_ids:
        e, s = ecc_by_id[pair_id], sim_by_id[pair_id]
        joined.append({"pair_id": pair_id, "subject_id": e["subject_id"], "lighting_a": e["lighting_a"], "lighting_b": e["lighting_b"], "ecc_scoreable": e["scoreable"], "similarity_scoreable": s["scoreable"], "ecc_contrast_score": e["contrast_score"], "similarity_contrast_score": s["contrast_score"], "ecc_lighting_score": e["lighting_score"], "similarity_lighting_score": s["lighting_score"], "ecc_cheek_iou_before": e["cheek_iou_before"], "ecc_cheek_iou_after": e["cheek_iou_after"], "similarity_cheek_iou_before": s["cheek_iou_before"], "similarity_cheek_iou_after": s["cheek_iou_after"], "ecc_ring_iou_after": e["ring_iou_after"], "similarity_ring_iou_after": s["ring_iou_after"], "cheek_iou_similarity_minus_ecc": (s["cheek_iou_after"] - e["cheek_iou_after"]) if s["cheek_iou_after"] is not None and e["cheek_iou_after"] is not None else None, "ring_iou_similarity_minus_ecc": (s["ring_iou_after"] - e["ring_iou_after"]) if s["ring_iou_after"] is not None and e["ring_iou_after"] is not None else None})
    _write_rows(output / "muct_alignment_comparison_scores.parquet", joined)
    frozen = ecc_report["synthetic_thresholds_frozen"]
    common_ids = {r["pair_id"] for r in joined if r["ecc_scoreable"] and r["similarity_scoreable"]}
    ecc_common = [ecc_by_id[i] for i in common_ids]; sim_common = [sim_by_id[i] for i in common_ids]
    def overlap_comparison(field: str) -> dict[str, Any]:
        pairs = [(e[field], s[field]) for e, s in zip(ecc_rows, similarity_rows) if e[field] is not None and s[field] is not None]
        diffs = [s - e for e, s in pairs]
        return {"pairs": len(pairs), "ecc_mean": float(np.mean([e for e, _ in pairs])) if pairs else None, "similarity_mean": float(np.mean([s for _, s in pairs])) if pairs else None, "similarity_minus_ecc_mean": float(np.mean(diffs)) if diffs else None, "similarity_better_pairs": sum(d > 1e-12 for d in diffs), "similarity_worse_pairs": sum(d < -1e-12 for d in diffs), "unchanged_pairs": sum(abs(d) <= 1e-12 for d in diffs)}
    lighting_breakdown = {}
    groups: dict[str, list[str]] = {}
    for row in joined: groups.setdefault(f"{row['lighting_a']}-{row['lighting_b']}", []).append(row["pair_id"])
    for name, ids in sorted(groups.items()):
        if len(ids) >= MIN_GROUP_SIZE_FOR_BREAKDOWN:
            egroup = [ecc_by_id[i] for i in ids]; sgroup = [sim_by_id[i] for i in ids]; common_group_ids = set(ids) & common_ids
            lighting_breakdown[name] = {"pairs": len(ids), "ecc": _comparison_method_metrics(egroup, "contrast", frozen["contrast"]) | {"lighting_aware": _comparison_method_metrics(egroup, "lighting_aware", frozen["lighting_aware"])}, "landmark_similarity": _comparison_method_metrics(sgroup, "contrast", frozen["contrast"]) | {"lighting_aware": _comparison_method_metrics(sgroup, "lighting_aware", frozen["lighting_aware"])}, "shared_scoreable_pairs": len(common_group_ids), "shared_ecc_flags": sum(ecc_by_id[i]["contrast_score"] > frozen["contrast"] for i in common_group_ids if ecc_by_id[i]["contrast_score"] is not None), "shared_similarity_flags": sum(sim_by_id[i]["contrast_score"] > frozen["contrast"] for i in common_group_ids if sim_by_id[i]["contrast_score"] is not None)}
    observed = {"pairs": ecc_report["pairs"], "ecc_scoreable_pairs": ecc_report["scoreable_pairs"], "ecc_contrast_flags": ecc_report["methods"]["contrast"]["flagged_changes"], "ecc_lighting_aware_flags": ecc_report["methods"]["lighting_aware"]["flagged_changes"], "similarity_scoreable_pairs": similarity_report["scoreable_pairs"], "similarity_contrast_flags": similarity_report["methods"]["contrast"]["flagged_changes"], "similarity_lighting_aware_flags": similarity_report["methods"]["lighting_aware"]["flagged_changes"]}
    report = {"dataset": "MUCT", "camera": "a", "baseline_reproduction": {"expected": {"pairs": 674, "ecc_scoreable_pairs": 672, "ecc_contrast_flags": 124, "ecc_lighting_aware_flags": 289}, "observed": observed, "matches_expected": all(observed[k] == v for k, v in {"pairs": 674, "ecc_scoreable_pairs": 672, "ecc_contrast_flags": 124, "ecc_lighting_aware_flags": 289}.items())}, "frozen_thresholds": frozen, "landmark_fit_indices": list(SIMILARITY_LANDMARK_INDICES), "landmark_fit_reason": "jawline, brow, nose, and outer-eye anchors provide face geometry outside the cheek and nearby ring masks", "mask_warp": "nearest-neighbor; reference mask unchanged; current mask uses the fitted current-to-reference transform; source-validity masks exclude output pixels sampled outside the current crop", "all_inputs": {"ecc": {"overlap": _overlap_summary([r for r in ecc_rows if r["scoreable"]]), "contrast": _comparison_method_metrics(ecc_rows, "contrast", frozen["contrast"]), "lighting_aware": _comparison_method_metrics(ecc_rows, "lighting_aware", frozen["lighting_aware"])}, "landmark_similarity": {"overlap": _overlap_summary([r for r in similarity_rows if r["scoreable"]]), "contrast": _comparison_method_metrics(similarity_rows, "contrast", frozen["contrast"]), "lighting_aware": _comparison_method_metrics(similarity_rows, "lighting_aware", frozen["lighting_aware"])}}, "shared_scoreable": {"pairs": len(common_ids), "ecc_contrast": _comparison_method_metrics(ecc_common, "contrast", frozen["contrast"]), "similarity_contrast": _comparison_method_metrics(sim_common, "contrast", frozen["contrast"]), "ecc_lighting_aware": _comparison_method_metrics(ecc_common, "lighting_aware", frozen["lighting_aware"]), "similarity_lighting_aware": _comparison_method_metrics(sim_common, "lighting_aware", frozen["lighting_aware"])}, "overlap_comparison": {"cheek_after": overlap_comparison("cheek_iou_after"), "ring_after": overlap_comparison("ring_iou_after")}, "by_lighting_pair": lighting_breakdown, "interpretation": "Descriptive comparison only: subjects repeat, MUCT has no verified genuine skin-change labels, and alignment/lighting can be associated with apparent flags without establishing causality."}
    (output / "muct_alignment_comparison_report.json").write_text(json.dumps(report, indent=2) + "\n")
    con = duckdb.connect(str(output / "muct_alignment_comparison_checks.duckdb")); con.execute("CREATE OR REPLACE TABLE comparison AS SELECT * FROM read_parquet(?)", [str(output / "muct_alignment_comparison_scores.parquet")]); checks = {"rows": con.execute("SELECT COUNT(*) FROM comparison").fetchone()[0], "same_pair_ids": con.execute("SELECT COUNT(DISTINCT pair_id) FROM comparison").fetchone()[0], "ecc_scoreable": con.execute("SELECT COUNT(*) FROM comparison WHERE ecc_scoreable").fetchone()[0], "similarity_scoreable": con.execute("SELECT COUNT(*) FROM comparison WHERE similarity_scoreable").fetchone()[0]}; (output / "muct_alignment_comparison_checks.json").write_text(json.dumps(checks, indent=2) + "\n"); con.close(); return report | {"checks": checks}


def run_muct(raw_dir: Path, output: Path, synthetic_report: Path, alignment_method: str = "ecc", artifact_prefix: str = "muct") -> dict[str, Any]:
    paths = extract_archives(raw_dir); output = output.resolve(); output.mkdir(parents=True, exist_ok=True)
    photo_dir = Path(paths["photo_dir"]); landmark_csv = Path(paths["landmark_csv"]); landmarks = load_landmarks(landmark_csv); pairs = build_pairs(photo_dir, landmark_csv)
    rows = [_score_pair_with_alignment(pair, landmarks, alignment_method) for pair in pairs]
    thresholds = json.loads(synthetic_report.read_text())["thresholds"]
    frozen = {"contrast": float(thresholds["contrast"]["validation_target_10pct"]["threshold"]), "lighting_aware": float(thresholds["lighting_aware"]["validation_target_10pct"]["threshold"])}
    manifest_rows = []
    for row in rows:
        for method, key in (("contrast", "contrast_score"), ("lighting_aware", "lighting_score")):
            row[f"flagged_{method}"] = bool(row["scoreable"] and row[key] is not None and row[key] > frozen[method])
        manifest_rows.append(row)
    _write_rows(output / f"{artifact_prefix}_camera_a_pairs.parquet", pairs); _write_rows(output / f"{artifact_prefix}_scores.parquet", manifest_rows)
    scoreable = [r for r in rows if r["scoreable"]]; shared = scoreable
    report = {"dataset": "MUCT", "camera": "a", "alignment_method": alignment_method, "source_urls": ["https://github.com/StephenMilborrow/muct", "https://milbo.org/muct/muct-details.html"], "archives_used": ["muct-a-jpg-v1.tar.gz", "muct-landmarks-v1.tar.gz"], "synthetic_thresholds_frozen": frozen, "pairing_rule": "all unordered pairs of distinct lighting IDs within each subject+glasses group, sorted by lighting ID", "region": "landmark polygon indices 39,41,48,59 on image-left inner cheek; nearby ring is 9x9 dilation restricted to convex face hull", "preprocessing": "each photo independently cropped to a 1.18x square landmark bounding box and resized to 64x64 before alignment", "subjects": len(set(r["subject_id"] for r in pairs)), "pairs": len(rows), "scoreable_pairs": len(scoreable), "shared_scoreable_pairs": len(shared), "region_valid_both": sum(r["region_valid_a"] and r["region_valid_b"] for r in rows), "methods": {"contrast": _metrics(rows, "contrast", frozen["contrast"]), "lighting_aware": _metrics(rows, "lighting_aware", frozen["lighting_aware"])}, "shared_scoreable": {"contrast": _metrics(shared, "contrast", frozen["contrast"]), "lighting_aware": _metrics(shared, "lighting_aware", frozen["lighting_aware"])}, "by_lighting_pair": {}}
    lighting_groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows: lighting_groups.setdefault(f"{r['lighting_a']}-{r['lighting_b']}", []).append(r)
    for name, group in sorted(lighting_groups.items()):
        if len(group) >= MIN_GROUP_SIZE_FOR_BREAKDOWN:
            report["by_lighting_pair"][name] = {"pairs": len(group), "contrast": _metrics(group, "contrast", frozen["contrast"]), "lighting_aware": _metrics(group, "lighting_aware", frozen["lighting_aware"])}
    report["lighting_setup_counts"] = {setup: sum(1 for r in rows if setup in (r["lighting_a"], r["lighting_b"])) for setup in sorted({r["lighting_a"] for r in rows} | {r["lighting_b"] for r in rows})}
    report["capture_protocol"] = "MUCT documentation says camera a is directly in front and each subject was photographed with all five webcams under two or three of ten lighting sets; it does not establish session timing."
    report["interpretation"] = "Flagged pairs are apparent changes under different capture conditions in a representative cheek region, not dark-mark detections or real skin changes over weeks."
    (output / f"{artifact_prefix}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    con = duckdb.connect(str(output / f"{artifact_prefix}_checks.duckdb")); con.execute("CREATE OR REPLACE TABLE pairs AS SELECT * FROM read_parquet(?)", [str(output / f"{artifact_prefix}_camera_a_pairs.parquet")])
    checks = {"duplicate_pair_ids": con.execute("SELECT COUNT(*) FROM (SELECT pair_id FROM pairs GROUP BY 1 HAVING COUNT(*) > 1)").fetchone()[0], "camera_values": con.execute("SELECT DISTINCT camera FROM pairs").fetchall(), "same_subject_and_glasses": con.execute("SELECT COUNT(*) FROM pairs WHERE subject_id IS NULL OR glasses IS NULL").fetchone()[0]}
    (output / f"{artifact_prefix}_checks.json").write_text(json.dumps(checks, indent=2) + "\n"); con.close(); return report | {"checks": checks}
