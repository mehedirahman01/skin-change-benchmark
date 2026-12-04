from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261204
SIZE = 64
TRANSFORMS = ("exposure", "warm_cast", "cool_cast", "directional_shadow", "shadow_crossing", "geometry")

def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)

def _synthetic_patch(rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    base = np.zeros((SIZE, SIZE, 3), dtype=np.float32); base[:] = np.array([185, 143, 122], np.float32)
    noise = rng.normal(0, 3.2, (SIZE, SIZE, 1)).astype(np.float32)
    low = cv2.GaussianBlur(rng.normal(0, 10, (SIZE, SIZE)).astype(np.float32), (0, 0), 7)[..., None]
    base += noise + low + (x[..., None] - SIZE / 2) * np.array([0.03, 0.02, 0.01], np.float32)
    cx = int(rng.integers(20, 44)); cy = int(rng.integers(20, 44)); rx = int(rng.integers(5, 9)); ry = int(rng.integers(4, 8))
    mask = (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1).astype(np.float32)
    base -= mask[..., None] * np.array([34, 26, 22], np.float32)
    return np.clip(base, 0, 255).astype(np.uint8), (cx-rx-2, cy-ry-2, cx+rx+3, cy+ry+3)

def _condition(image: np.ndarray, kind: str, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    out = image.astype(np.float32)
    if kind == "exposure":
        factor = float(rng.uniform(0.72, 1.28)); out *= factor; desc = f"factor={factor:.3f}"
    elif kind == "warm_cast":
        out *= np.array([1.13, 1.03, 0.88], np.float32); desc = "rgb_scale=1.13,1.03,0.88"
    elif kind == "cool_cast":
        out *= np.array([0.88, 1.02, 1.14], np.float32); desc = "rgb_scale=0.88,1.02,1.14"
    else:
        yy, xx = np.mgrid[0:SIZE, 0:SIZE]
        if kind == "directional_shadow":
            grad = np.clip((xx + yy) / (2 * SIZE), 0, 1); out *= (0.72 + 0.38 * grad)[..., None]; desc = "diagonal_gradient"
        elif kind == "shadow_crossing":
            band = ((xx - yy * 0.35 > 23) & (xx - yy * 0.35 < 32)).astype(np.float32); out *= (1 - 0.42 * band)[..., None]; desc = "diagonal_band"
        else:
            angle = float(rng.uniform(-7, 7)); tx = float(rng.uniform(-3, 3)); ty = float(rng.uniform(-3, 3))
            m = cv2.getRotationMatrix2D((SIZE/2, SIZE/2), angle, float(rng.uniform(.96, 1.04))); m[:, 2] += [tx, ty]
            out = cv2.warpAffine(out, m, (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT_101); desc = f"affine_angle={angle:.2f},tx={tx:.2f},ty={ty:.2f}"
    return np.clip(out, 0, 255).astype(np.uint8), desc

def _mark_adjust(image: np.ndarray, box: tuple[int, int, int, int], strength: float) -> np.ndarray:
    x0, y0, x1, y1 = box; out = image.astype(np.float32).copy(); out[y0:y1, x0:x1] += strength
    return np.clip(out, 0, 255).astype(np.uint8)

def _score(ref: np.ndarray, cur: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, bool]:
    g0 = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255; g1 = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(g0, g1, warp, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 80, 1e-5))
        aligned = cv2.warpAffine(cur, warp, (SIZE, SIZE), flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    except cv2.error:
        return float("nan"), False
    x0, y0, x1, y1 = box; mark = cv2.cvtColor(aligned[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(float); refmark = cv2.cvtColor(ref[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(float)
    ring = np.zeros((SIZE, SIZE), np.uint8); cv2.rectangle(ring, (x0-5,y0-5), (x1+5,y1+5), 1, -1); cv2.rectangle(ring, (x0,y0), (x1,y1), 0, -1)
    ref_ring = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)[ring.astype(bool)].astype(float); cur_ring = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)[ring.astype(bool)].astype(float)
    return float(abs((ref_ring.mean()-refmark.mean()) - (cur_ring.mean()-mark.mean()))), True

def generate(root: Path, n_patches: int = 30, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed); root = root.resolve(); imgdir = root / "images"; imgdir.mkdir(parents=True, exist_ok=True)
    patches=[]; pairs=[]
    for i in range(n_patches):
        split = "train" if i < n_patches*.6 else "validation" if i < n_patches*.8 else "test"; pid=f"patch-{i:04d}"
        base, box = _synthetic_patch(rng); base_path=imgdir/f"{pid}_base.png"; cv2.imwrite(str(base_path), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
        patches.append({"patch_id":pid,"split":split,"base_image":str(base_path.relative_to(root)),"mark_x0":box[0],"mark_y0":box[1],"mark_x1":box[2],"mark_y1":box[3]})
        for t in TRANSFORMS:
            cond_seed=int(rng.integers(0, 2**31-1))
            for label, adj in [(0,0.0),(1,12.0)]:
                cur = _mark_adjust(base, box, adj); transformed, detail = _condition(cur, t, np.random.default_rng(cond_seed))
                pair_id=f"pair-{i:04d}-{t}-{label}"; p=imgdir/f"{pair_id}.png"; cv2.imwrite(str(p), cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR))
                pairs.append({"pair_id":pair_id,"patch_id":pid,"reference_image":str(base_path.relative_to(root)),"current_image":str(p.relative_to(root)),"transform":t,"transform_detail":detail,"label":label,"split":split,"condition_seed":cond_seed,"mark_x0":box[0],"mark_y0":box[1],"mark_x1":box[2],"mark_y1":box[3]})
    _write_rows(root/"manifests"/"patches.parquet", patches); _write_rows(root/"manifests"/"pairs.parquet", pairs); return {"root":str(root),"patches":len(patches),"pairs":len(pairs),"seed":seed}

def run_benchmark(root: Path) -> dict[str, Any]:
    root=root.resolve(); pairs=pq.read_table(root/"manifests"/"pairs.parquet").to_pylist(); rows=[]
    for r in pairs:
        ref=cv2.cvtColor(cv2.imread(str(root/r["reference_image"])),cv2.COLOR_BGR2RGB); cur=cv2.cvtColor(cv2.imread(str(root/r["current_image"])),cv2.COLOR_BGR2RGB); box=(r["mark_x0"],r["mark_y0"],r["mark_x1"],r["mark_y1"])
        score, ok=_score(ref,cur,box); raw=float(np.mean(np.abs(ref.astype(float)-cur.astype(float))))
        rows.append({**r,"raw_diff":raw,"contrast_score":score,"scoreable":ok})
    val=[r for r in rows if r["split"]=="validation" and r["scoreable"]]; contrast_threshold=float(np.median([r["contrast_score"] for r in val if r["label"]==0])); raw_threshold=float(np.median([r["raw_diff"] for r in val if r["label"]==0]))
    for r in rows:
        r["predicted_change"] = int(r["contrast_score"] > contrast_threshold) if r["scoreable"] else None; r["raw_predicted_change"] = int(r["raw_diff"] > raw_threshold); r["error"] = int(r["scoreable"] and r["predicted_change"] != r["label"])
    _write_rows(root/"results"/"pair_scores.parquet", rows)
    def metrics(sub, pred="predicted_change"):
        scored=[r for r in sub if r[pred] is not None] if pred=="predicted_change" else sub; no=[r for r in scored if r["label"]==0]; ch=[r for r in scored if r["label"]==1]
        return {"pairs":len(sub),"scoreable":len(scored)/len(sub) if sub else 0,"false_change_rate":sum(r[pred]==1 for r in no)/len(no) if no else 0,"detection_rate":sum(r[pred]==1 for r in ch)/len(ch) if ch else 0}
    test=[r for r in rows if r["split"]=="test"]; breakdown={t:metrics([r for r in test if r["transform"]==t]) for t in TRANSFORMS}
    report={"seed":SEED,"thresholds":{"contrast_validation_median_no_change":contrast_threshold,"raw_validation_median_no_change":raw_threshold},"test_estimated_alignment":metrics(test),"test_raw_pixel":metrics(test,"raw_predicted_change"),"by_transform":breakdown,"known_transform_alignment_not_used":True}
    failures=sorted([r for r in test if r["scoreable"] and r["error"]], key=lambda r:(r["transform"],r["pair_id"]))[:10]; _write_rows(root/"results"/"example_failures.parquet", failures); (root/"results"/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    con=duckdb.connect(str(root/"results"/"checks.duckdb")); con.execute("CREATE OR REPLACE TABLE pairs AS SELECT * FROM read_parquet(?)",[str(root/"manifests"/"pairs.parquet")]); con.execute("CREATE OR REPLACE TABLE scores AS SELECT * FROM read_parquet(?)",[str(root/"results"/"pair_scores.parquet")])
    checks={"duplicate_pair_ids":con.execute("SELECT COUNT(*) FROM (SELECT pair_id FROM pairs GROUP BY 1 HAVING COUNT(*)>1)").fetchone()[0],"label_counts":con.execute("SELECT label, COUNT(*) n FROM pairs GROUP BY 1 ORDER BY 1").fetchall(),"split_leakage":con.execute("SELECT COUNT(*) FROM (SELECT patch_id, COUNT(DISTINCT split) n FROM pairs GROUP BY 1 HAVING n>1)").fetchone()[0],"missing_images":sum(not (root/r["reference_image"]).is_file() or not (root/r["current_image"]).is_file() for r in pairs)}
    (root/"results"/"checks.json").write_text(json.dumps(checks,indent=2,default=str)+"\n"); con.close(); return report | {"checks":checks,"failure_count":len(failures)}
