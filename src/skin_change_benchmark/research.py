from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .benchmark import SEED, SIZE, TRANSFORMS, _write_rows, generate

FRESH_SEED = 20261205
TARGET_FALSE_ALERT_RATE = 0.10


def _estimate_alignment(ref: np.ndarray, cur: np.ndarray) -> tuple[np.ndarray | None, bool]:
    g0 = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g1 = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            g0, g1, warp, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
        )
        return warp, True
    except cv2.error:
        return None, False


def _warp_aligned(image: np.ndarray, warp: np.ndarray, interpolation: int) -> np.ndarray:
    """Apply the same current-to-reference warp used by the existing scorer."""
    return cv2.warpAffine(
        image, warp, (SIZE, SIZE),
        flags=cv2.WARP_INVERSE_MAP | interpolation,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _align(ref: np.ndarray, cur: np.ndarray) -> tuple[np.ndarray | None, bool]:
    warp, ok = _estimate_alignment(ref, cur)
    if not ok or warp is None:
        return None, False
    return _warp_aligned(cur, warp, cv2.INTER_LINEAR), True


def _regions(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = box
    mark = image[y0:y1, x0:x1].astype(np.float32).reshape(-1, 3).mean(axis=0)
    ring = np.zeros((SIZE, SIZE), np.uint8)
    cv2.rectangle(ring, (x0 - 5, y0 - 5), (x1 + 5, y1 + 5), 1, -1)
    cv2.rectangle(ring, (x0, y0), (x1, y1), 0, -1)
    nearby = image[ring.astype(bool)].astype(np.float32).reshape(-1, 3).mean(axis=0)
    return mark, nearby


def _scores(ref: np.ndarray, cur: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, bool]:
    """Return current grayscale contrast score and the distinct RGB-relative score.

    The alternative uses (nearby_skin - mark) / nearby_skin separately for R, G, B.
    This is invariant to a channel-wise multiplicative brightness change when the
    illumination is locally uniform, while retaining chromatic information.
    """
    aligned, ok = _align(ref, cur)
    if not ok or aligned is None:
        return float("nan"), float("nan"), False
    ref_mark, ref_ring = _regions(ref, box)
    cur_mark, cur_ring = _regions(aligned, box)
    ref_gray_mark = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)[box[1]:box[3], box[0]:box[2]].astype(float).mean()
    cur_gray_mark = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)[box[1]:box[3], box[0]:box[2]].astype(float).mean()
    # This reproduces the existing baseline's score, but keeps it beside the new score.
    ref_gray_ring = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    cur_gray_ring = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
    x0, y0, x1, y1 = box
    ring_mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.rectangle(ring_mask, (x0 - 5, y0 - 5), (x1 + 5, y1 + 5), 1, -1)
    cv2.rectangle(ring_mask, (x0, y0), (x1, y1), 0, -1)
    old_score = abs((ref_gray_ring[ring_mask.astype(bool)].mean() - ref_gray_mark) - (cur_gray_ring[ring_mask.astype(bool)].mean() - cur_gray_mark))
    ref_relative = (ref_ring - ref_mark) / np.maximum(ref_ring, 1.0)
    cur_relative = (cur_ring - cur_mark) / np.maximum(cur_ring, 1.0)
    lighting_score = float(np.mean(np.abs(ref_relative - cur_relative)))
    return float(old_score), lighting_score, True


def score_dataset(root: Path) -> list[dict[str, Any]]:
    root = root.resolve()
    pairs = pq.read_table(root / "manifests" / "pairs.parquet").to_pylist()
    rows = []
    for row in pairs:
        ref = cv2.cvtColor(cv2.imread(str(root / row["reference_image"])), cv2.COLOR_BGR2RGB)
        cur = cv2.cvtColor(cv2.imread(str(root / row["current_image"])), cv2.COLOR_BGR2RGB)
        box = (row["mark_x0"], row["mark_y0"], row["mark_x1"], row["mark_y1"])
        contrast, lighting, scoreable = _scores(ref, cur, box)
        rows.append({**row, "raw_diff": float(np.mean(np.abs(ref.astype(float) - cur.astype(float)))), "contrast_score": contrast, "lighting_score": lighting, "scoreable": scoreable})
    _write_rows(root / "results" / "research_scores.parquet", rows)
    return rows


def _predict(rows: list[dict[str, Any]], method: str, threshold: float) -> None:
    score_key = {"raw_pixel": "raw_diff", "contrast": "contrast_score", "lighting_aware": "lighting_score"}[method]
    for row in rows:
        row[f"pred_{method}"] = int(row[score_key] > threshold) if row["scoreable"] or method == "raw_pixel" else None


def _metrics(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    pred_key = f"pred_{method}"
    scored = [r for r in rows if r[pred_key] is not None]
    no = [r for r in scored if r["label"] == 0]; changed = [r for r in scored if r["label"] == 1]
    return {
        "pairs": len(rows), "scoreable_pairs": len(scored), "abstentions": len(rows) - len(scored),
        "coverage_all": len(scored) / len(rows) if rows else 0.0,
        "false_change_rate": sum(r[pred_key] == 1 for r in no) / len(no) if no else 0.0,
        "detection_rate": sum(r[pred_key] == 1 for r in changed) / len(changed) if changed else 0.0,
        "no_change_scored": len(no), "change_scored": len(changed),
    }


def _select_threshold(validation: list[dict[str, Any]], method: str, target_fpr: float) -> tuple[float, dict[str, Any]]:
    key = {"raw_pixel": "raw_diff", "contrast": "contrast_score", "lighting_aware": "lighting_score"}[method]
    scored = [r for r in validation if r["scoreable"] or method == "raw_pixel"]
    candidates = sorted({float(r[key]) for r in scored if np.isfinite(r[key])} | {float("inf")})
    evaluated = []
    for threshold in candidates:
        no = [r for r in scored if r["label"] == 0]; changed = [r for r in scored if r["label"] == 1]
        fpr = sum(r[key] > threshold for r in no) / len(no) if no else 0.0
        tpr = sum(r[key] > threshold for r in changed) / len(changed) if changed else 0.0
        evaluated.append((threshold, fpr, tpr))
    eligible = [x for x in evaluated if x[1] <= target_fpr]
    chosen = max(eligible or evaluated, key=lambda x: (x[2], -x[1], x[0] if np.isfinite(x[0]) else float("inf")))
    return chosen[0], {"threshold": chosen[0], "validation_false_change_rate": chosen[1], "validation_detection_rate": chosen[2], "target_false_change_rate": target_fpr}


def _median_no_change(validation: list[dict[str, Any]], method: str) -> float:
    key = {"raw_pixel": "raw_diff", "contrast": "contrast_score", "lighting_aware": "lighting_score"}[method]
    return float(np.median([r[key] for r in validation if r["label"] == 0 and (r["scoreable"] or method == "raw_pixel")]))


def _comparison_rows(rows: list[dict[str, Any]], thresholds: dict[str, dict[str, float]], scope_name: str, scope: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for method, variants in thresholds.items():
        for variant, threshold in variants.items():
            _predict(rows, method, threshold)
            metrics = _metrics(scope, method)
            output.append({"scope": scope_name, "transform": "all", "method": method, "threshold_variant": variant, "threshold": threshold, **metrics})
            for transform in TRANSFORMS:
                subset = [r for r in scope if r["transform"] == transform]
                output.append({"scope": scope_name, "transform": transform, "method": method, "threshold_variant": variant, "threshold": threshold, **_metrics(subset, method)})
    return output


def run_research(root: Path, fresh_root: Path, n_patches: int = 30) -> dict[str, Any]:
    root = root.resolve(); fresh_root = fresh_root.resolve()
    generate(root, n_patches, SEED); current = score_dataset(root)
    validation = [r for r in current if r["split"] == "validation"]
    methods = ("raw_pixel", "contrast", "lighting_aware")
    thresholds: dict[str, dict[str, float]] = {}
    threshold_report = {}
    for method in methods:
        legacy = _median_no_change(validation, method)
        tuned, details = _select_threshold(validation, method, TARGET_FALSE_ALERT_RATE)
        thresholds[method] = {"legacy_median_no_change": legacy, "validation_target_10pct": tuned}
        threshold_report[method] = {"legacy_median_no_change": legacy, "validation_target_10pct": details}
    shared = [r for r in current if r["scoreable"]]
    current_table = _comparison_rows(current, thresholds, "current_test_all_pairs", [r for r in current if r["split"] == "test"])
    current_table += _comparison_rows(current, thresholds, "current_test_shared_scoreable", [r for r in current if r["split"] == "test" and r["scoreable"]])
    generate(fresh_root, n_patches, FRESH_SEED)
    fresh = score_dataset(fresh_root)
    fresh_test = [r for r in fresh if r["split"] == "test"]
    fresh_shared = [r for r in fresh_test if r["scoreable"]]
    fresh_table = _comparison_rows(fresh, thresholds, "fresh_test_all_pairs", fresh_test)
    fresh_table += _comparison_rows(fresh, thresholds, "fresh_test_shared_scoreable", fresh_shared)
    results_dir = root / "results"; results_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(results_dir / "comparison_table.parquet", current_table + fresh_table)
    failures = []
    for row in fresh_test:
        # A representative false alert from the selected 10%-validation operating point.
        if row["scoreable"] and row["lighting_score"] > thresholds["lighting_aware"]["validation_target_10pct"] and row["label"] == 0:
            failures.append(row)
    _write_rows(results_dir / "research_failures.parquet", failures[:10])
    report = {
        "seed_current": SEED, "seed_fresh": FRESH_SEED, "fresh_set": True, "synthetic_only": True,
        "target_false_alert_rate": TARGET_FALSE_ALERT_RATE, "thresholds_frozen_before_fresh_test": True,
        "threshold_selection_validation_only": True, "thresholds": threshold_report,
        "current_test": current_table, "fresh_test": fresh_table,
        "alternative_hypothesis": "Channel-wise relative mark/ring contrast reduces alerts from uniform exposure and color casts.",
        "alternative_assumption": "Nearby ring and mark receive approximately the same multiplicative illumination per channel; a shadow crossing the mark violates this.",
    }
    (results_dir / "research_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    con = duckdb.connect(str(results_dir / "research_checks.duckdb"))
    con.execute("CREATE OR REPLACE TABLE fresh_pairs AS SELECT * FROM read_parquet(?)", [str(fresh_root / "manifests" / "pairs.parquet")])
    checks = {
        "fresh_duplicate_pair_ids": con.execute("SELECT COUNT(*) FROM (SELECT pair_id FROM fresh_pairs GROUP BY 1 HAVING COUNT(*) > 1)").fetchone()[0],
        "fresh_split_leakage": con.execute("SELECT COUNT(*) FROM (SELECT patch_id, COUNT(DISTINCT split) n FROM fresh_pairs GROUP BY 1 HAVING n > 1)").fetchone()[0],
        "fresh_missing_images": sum(not (fresh_root / r["reference_image"]).is_file() or not (fresh_root / r["current_image"]).is_file() for r in fresh),
    }
    (results_dir / "research_checks.json").write_text(json.dumps(checks, indent=2) + "\n"); con.close()
    return {"thresholds": threshold_report, "fresh_test": fresh_table, "checks": checks}
