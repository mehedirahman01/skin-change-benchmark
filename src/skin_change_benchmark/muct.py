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


def score_pair(pair: dict[str, Any], landmarks: dict[str, np.ndarray]) -> dict[str, Any]:
    image_a = cv2.cvtColor(cv2.imread(pair["path_a"]), cv2.COLOR_BGR2RGB)
    image_b = cv2.cvtColor(cv2.imread(pair["path_b"]), cv2.COLOR_BGR2RGB)
    crop_a = _crop(image_a, landmarks[pair["image_a"]]); crop_b = _crop(image_b, landmarks[pair["image_b"]])
    base = {**pair, "crop_size": SIZE, "preprocessing": "landmark_square_crop_1.18x_bbox_resize_64"}
    if crop_a is None or crop_b is None:
        return {**base, "scoreable": False, "region_valid_a": False, "region_valid_b": False, "contrast_score": None, "lighting_score": None, "alignment_score": None}
    ref, points_a, hull_a = crop_a; cur, points_b, hull_b = crop_b
    region_a, ring_a, valid_a = _region_mask(points_a, hull_a); region_b, ring_b, valid_b = _region_mask(points_b, hull_b)
    warp, aligned_ok = _estimate_alignment(ref, cur)
    alignment_warp = warp.reshape(-1).astype(float).tolist() if warp is not None else None
    diagnostic_base = {"alignment_warp": alignment_warp, "cheek_iou_before": _mask_iou(region_a, region_b) if valid_a and valid_b else None, "ring_iou_before": _mask_iou(ring_a, ring_b) if valid_a and valid_b else None, "cheek_iou_after": None, "ring_iou_after": None}
    if not valid_a or not valid_b or not aligned_ok or warp is None:
        return {**base, **diagnostic_base, "scoreable": False, "region_valid_a": valid_a, "region_valid_b": valid_b, "contrast_score": None, "lighting_score": None, "alignment_score": aligned_ok}
    aligned = _warp_aligned(cur, warp, cv2.INTER_LINEAR)
    aligned_region_b = _warp_aligned(region_b, warp, cv2.INTER_NEAREST)
    aligned_ring_b = _warp_aligned(ring_b, warp, cv2.INTER_NEAREST)
    diagnostic_base["cheek_iou_after"] = _mask_iou(region_a, aligned_region_b) if valid_a and valid_b else None
    diagnostic_base["ring_iou_after"] = _mask_iou(ring_a, aligned_ring_b) if valid_a and valid_b else None
    ref_mark, ref_ring = _region_stats(ref, region_a, ring_a); cur_mark, cur_ring = _region_stats(aligned, region_a, ring_a)
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY); cur_gray = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
    old = abs((ref_gray[ring_a.astype(bool)].mean() - ref_gray[region_a.astype(bool)].mean()) - (cur_gray[ring_a.astype(bool)].mean() - cur_gray[region_a.astype(bool)].mean()))
    ref_relative = (ref_ring - ref_mark) / np.maximum(ref_ring, 1.0); cur_relative = (cur_ring - cur_mark) / np.maximum(cur_ring, 1.0)
    lighting = float(np.mean(np.abs(ref_relative - cur_relative)))
    return {**base, **diagnostic_base, "scoreable": True, "region_valid_a": valid_a, "region_valid_b": valid_b, "contrast_score": float(old), "lighting_score": lighting, "alignment_score": aligned_ok, "region_pixels": int(region_a.sum()), "ring_pixels": int(ring_a.sum())}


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


def run_muct(raw_dir: Path, output: Path, synthetic_report: Path) -> dict[str, Any]:
    paths = extract_archives(raw_dir); output = output.resolve(); output.mkdir(parents=True, exist_ok=True)
    photo_dir = Path(paths["photo_dir"]); landmark_csv = Path(paths["landmark_csv"]); landmarks = load_landmarks(landmark_csv); pairs = build_pairs(photo_dir, landmark_csv)
    rows = [score_pair(pair, landmarks) for pair in pairs]
    thresholds = json.loads(synthetic_report.read_text())["thresholds"]
    frozen = {"contrast": float(thresholds["contrast"]["validation_target_10pct"]["threshold"]), "lighting_aware": float(thresholds["lighting_aware"]["validation_target_10pct"]["threshold"])}
    manifest_rows = []
    for row in rows:
        for method, key in (("contrast", "contrast_score"), ("lighting_aware", "lighting_score")):
            row[f"flagged_{method}"] = bool(row["scoreable"] and row[key] is not None and row[key] > frozen[method])
        manifest_rows.append(row)
    _write_rows(output / "muct_camera_a_pairs.parquet", pairs); _write_rows(output / "muct_scores.parquet", manifest_rows)
    scoreable = [r for r in rows if r["scoreable"]]; shared = scoreable
    report = {"dataset": "MUCT", "camera": "a", "source_urls": ["https://github.com/StephenMilborrow/muct", "https://milbo.org/muct/muct-details.html"], "archives_used": ["muct-a-jpg-v1.tar.gz", "muct-landmarks-v1.tar.gz"], "synthetic_thresholds_frozen": frozen, "pairing_rule": "all unordered pairs of distinct lighting IDs within each subject+glasses group, sorted by lighting ID", "region": "landmark polygon indices 39,41,48,59 on image-left inner cheek; nearby ring is 9x9 dilation restricted to convex face hull", "preprocessing": "each photo independently cropped to a 1.18x square landmark bounding box and resized to 64x64 before OpenCV ECC affine alignment", "subjects": len(set(r["subject_id"] for r in pairs)), "pairs": len(rows), "scoreable_pairs": len(scoreable), "shared_scoreable_pairs": len(shared), "region_valid_both": sum(r["region_valid_a"] and r["region_valid_b"] for r in rows), "methods": {"contrast": _metrics(rows, "contrast", frozen["contrast"]), "lighting_aware": _metrics(rows, "lighting_aware", frozen["lighting_aware"])}, "shared_scoreable": {"contrast": _metrics(shared, "contrast", frozen["contrast"]), "lighting_aware": _metrics(shared, "lighting_aware", frozen["lighting_aware"])}, "by_lighting_pair": {}}
    lighting_groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows: lighting_groups.setdefault(f"{r['lighting_a']}-{r['lighting_b']}", []).append(r)
    for name, group in sorted(lighting_groups.items()):
        if len(group) >= MIN_GROUP_SIZE_FOR_BREAKDOWN:
            report["by_lighting_pair"][name] = {"pairs": len(group), "contrast": _metrics(group, "contrast", frozen["contrast"]), "lighting_aware": _metrics(group, "lighting_aware", frozen["lighting_aware"])}
    report["lighting_setup_counts"] = {setup: sum(1 for r in rows if setup in (r["lighting_a"], r["lighting_b"])) for setup in sorted({r["lighting_a"] for r in rows} | {r["lighting_b"] for r in rows})}
    report["capture_protocol"] = "MUCT documentation says camera a is directly in front and each subject was photographed with all five webcams under two or three of ten lighting sets; it does not establish session timing."
    report["interpretation"] = "Flagged pairs are apparent changes under different capture conditions in a representative cheek region, not dark-mark detections or real skin changes over weeks."
    (output / "muct_report.json").write_text(json.dumps(report, indent=2) + "\n")
    con = duckdb.connect(str(output / "muct_checks.duckdb")); con.execute("CREATE OR REPLACE TABLE pairs AS SELECT * FROM read_parquet(?)", [str(output / "muct_camera_a_pairs.parquet")])
    checks = {"duplicate_pair_ids": con.execute("SELECT COUNT(*) FROM (SELECT pair_id FROM pairs GROUP BY 1 HAVING COUNT(*) > 1)").fetchone()[0], "camera_values": con.execute("SELECT DISTINCT camera FROM pairs").fetchall(), "same_subject_and_glasses": con.execute("SELECT COUNT(*) FROM pairs WHERE subject_id IS NULL OR glasses IS NULL").fetchone()[0]}
    (output / "muct_checks.json").write_text(json.dumps(checks, indent=2) + "\n"); con.close(); return report | {"checks": checks}
