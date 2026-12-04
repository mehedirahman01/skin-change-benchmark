# Research note: lighting-aware comparison

## Question and evidence

The development evidence is the original 30-patch benchmark and its reviewed failures. The existing aligned grayscale contrast score produced a 54.8% false-change rate and 84.8% detection rate on its held-out synthetic test, with 88.9% score coverage. The raw-pixel score produced a 41.7% false-change rate and 50.0% detection rate. These numbers motivated testing decision thresholds separately from score design.

The current grayscale score is an existing-project baseline: after OpenCV ECC affine alignment, it computes the absolute change in grayscale mark-vs-nearby-ring contrast. The alternative is our own hypothesis, not a trained model or a claim from a paper: compare `(nearby_skin - mark) / nearby_skin` per RGB channel, then average the absolute change across channels. The intended assumption is that mark and ring share approximately uniform multiplicative, channel-wise illumination. A shadow crossing the mark violates that assumption because nearby skin may not receive the same light as the mark.

Thresholds are selected from the current validation split only. The `legacy_median_no_change` variant preserves the old threshold rule. The `validation_target_10pct` variant selects the threshold with the highest validation detection rate at no more than 10% validation false alerts. The fresh set uses a new base-patch seed and frozen thresholds.

## Reproducible command

```bash
PYTHONPATH=src .venv/bin/python -m skin_change_benchmark.cli \
  --mode research \
  --output data/research_current \
  --fresh-output data/research_fresh \
  --patches 30
```

The generated comparison table is `data/research_current/results/comparison_table.parquet`; the complete report is `data/research_current/results/research_report.json`.

## Fresh synthetic test: selected thresholds

Metrics below use all 72 fresh test pairs. `coverage` is scoreable pairs divided by all pairs. False alerts and detection are calculated among scoreable pairs. The shared-scoreable subset has 61 pairs for the two aligned methods; its rates are shown in parentheses.

| method | validation threshold | false-change rate | detection rate | coverage | abstentions |
|---|---:|---:|---:|---:|---:|
| raw pixel | 19.9805 | 5.6% (6.5%) | 5.6% (6.7%) | 100.0% | 0 |
| original grayscale contrast | 10.5432 | 3.2% (3.2%) | 20.0% (20.0%) | 84.7% | 11 |
| lighting-aware RGB-relative | 0.0690 | 3.2% (3.2%) | **33.3% (33.3%)** | 84.7% | 11 |

At the comparable 3.2% fresh false-alert rate, the alternative improved detection by 13.3 percentage points over the tuned original contrast score, with no coverage change. It did not improve coverage or reduce false alerts. This is a positive result only for this controlled synthetic setting.

By transform for the selected thresholds, original contrast versus lighting-aware detection was: exposure 33.3% vs 50.0%, warm cast 16.7% vs 66.7%, cool cast 16.7% vs 16.7%, directional shadow 0% vs 0%, shadow crossing 100% vs 100% among the 25% scoreable pairs, and geometry 0% vs 0%. Both aligned methods had 0% false alerts on every transform except shadow crossing, where both had 100% false alerts among scoreable pairs.

## Failure example

`data/research_current/results/research_failures.parquet` includes `pair-0029-shadow_crossing-0`, a true no-change pair. The diagonal shadow crosses the mark; the lighting-aware score is `0.1083`, above its frozen threshold `0.0690`, so it predicts a change. This is the expected failure mode for the local-ring illumination assumption.

## Scope and next data

The result is synthetic only: all images are controlled simulations, not real skin photographs, and it does not establish accuracy on real skin change. DPR is a future source of synthetic relighting data: <https://zhhoper.github.io/version_0/dpr.html>. BecomingLit is a future test on real lighting and camera viewpoints: <https://github.com/jonathsch/becominglit-dataset>. Ingestion of both remains deferred.

## MUCT camera-A transfer experiment

The MUCT source documentation says camera A is directly in front of the subject, each subject was photographed with two or three of ten lighting sets, and filenames encode subject, lighting, camera, sex, and glasses. It does not establish session timing, so this experiment makes no timing claim. The loader used only `muct-a-jpg-v1.tar.gz` and `muct-landmarks-v1.tar.gz`, inspected `muct76-opencv.csv`, and paired every unordered combination of distinct lighting IDs within each subject+glasses group. The official sources are the [MUCT repository](https://github.com/StephenMilborrow/muct) and [capture/filename documentation](https://milbo.org/muct/muct-details.html).

For each photo, the 76 OpenCV landmarks define a 1.18× square face crop resized to 64×64. The shared representative cheek region is the polygon `(39, 41, 48, 59)` on the image-left inner cheek; its nearby reference ring is a 9×9 dilation clipped to the convex landmark face hull. This is a representative cheek-region test, not a dark-mark label. Landmark cropping standardizes scale, while existing OpenCV ECC estimates residual affine alignment; synthetic thresholds are therefore exploratory because the crop and real-photo texture differ from synthetic patches.

Run the synthetic reproduction first so the frozen threshold file exists:

```bash
PYTHONPATH=src .venv/bin/python -m skin_change_benchmark.cli \
  --mode research \
  --output data/research_current \
  --fresh-output data/research_fresh \
  --patches 30
```

Then run the MUCT command:

```bash
PYTHONPATH=src .venv/bin/python -m skin_change_benchmark.cli \
  --mode muct \
  --muct-root data/muct_raw \
  --synthetic-report data/research_current/results/research_report.json \
  --output data/muct_eval
```

Observed run: 276 subjects, 674 pairs, 672 scoreable pairs, and 2 abstentions. Frozen synthetic thresholds were 10.5432 for grayscale contrast and 0.06904 for RGB-relative contrast. Grayscale contrast flagged 124 pairs; RGB-relative contrast flagged 289. On the 672 shared scoreable pairs, the same counts apply. These are apparent changes under different capture conditions. They do not establish dark-mark tracking accuracy or detection of real skin changes over weeks. See `data/muct_eval/muct_report.json`, `muct_scores.parquet`, and `muct_checks.json`; the photos and landmarks remain local and ignored.

## MUCT cheek-alignment diagnostic

The diagnostic reproduces the baseline first, then exposes the exact ECC 2×3 transform already used for image alignment. Photo A remains the reference. The current photo's landmark cheek and ring masks are warped with `WARP_INVERSE_MAP | INTER_NEAREST`, matching the existing image warp direction; no transform estimation, score formula, threshold, or abstention rule changes.

Run the diagnostic with:

```bash
PYTHONPATH=src .venv/bin/python -m skin_change_benchmark.cli \
  --mode muct-diagnostic \
  --muct-root data/muct_raw \
  --synthetic-report data/research_current/results/research_report.json \
  --output data/muct_eval
```

The baseline reproduced exactly: 674 pairs, 672 scored, 124 grayscale flags, and 289 RGB-relative flags. There were 0 ECC alignment failures and 2 invalid cheek-mask pairs, which account for the 2 abstentions. The mask IoU diagnostic was available for all 672 scored pairs.

| diagnostic quantity | cheek mask | nearby ring |
|---|---:|---:|
| mean IoU before alignment | 0.5468 | 0.6565 |
| mean IoU after alignment | 0.5537 | 0.6620 |
| mean change | +0.0069 | +0.0055 |
| pairs with improved IoU | 306 / 672 | 325 / 672 |

For a descriptive comparison, the 672 valid pairs were split at the median post-alignment cheek IoU of 0.5714. This is not a new rejection threshold. Lower-or-equal-overlap pairs numbered 339; higher-overlap pairs numbered 333.

| post-alignment overlap group | grayscale flags | grayscale flag rate | RGB-relative flags | RGB-relative flag rate |
|---|---:|---:|---:|---:|
| lower/equal IoU, n=339 | 80 | 23.6% | 156 | 46.0% |
| higher IoU, n=333 | 44 | 13.2% | 133 | 39.9% |

Answer: yes, apparent-change flags occurred more often in the lower-overlap group for both methods. The association was stronger for grayscale contrast in relative terms, while RGB-relative contrast had higher flag rates in both groups. This does not show that poor alignment caused the flags: subjects contribute multiple pairs, lighting can affect both overlap and scores, and the split is descriptive only. By lighting pair, the diagnostic is in `data/muct_eval/muct_diagnostic_report.json`; all eight groups met the minimum size of five pairs.

Aggregate outputs are `muct_diagnostic_scores.parquet`, `muct_diagnostic_report.json`, and `muct_diagnostic_checks.json`. Photos, landmarks, and generated artifacts remain local and ignored.

## Landmark-similarity alignment comparison

The exact comparison command is:

```bash
PYTHONPATH=src .venv/bin/python -m skin_change_benchmark.cli \
  --mode muct-comparison \
  --muct-root data/muct_raw \
  --synthetic-report data/research_current/results/research_report.json \
  --output data/muct_eval
```

The ECC method is the existing baseline. The new method fits one `estimateAffinePartial2D` similarity transform from current to reference using fixed landmark indices `(0, 4, 8, 12, 16, 21, 26, 27, 30, 33, 36, 45)`: five jawline anchors, two brow anchors, three nose anchors, and two outer-eye corners. These were chosen as face-geometry anchors before looking at results and are outside the cheek polygon `(39, 41, 48, 59)` and its nearby ring. The reference mask is unchanged; the current cheek/ring masks and a source-validity mask are warped with nearest-neighbor interpolation. Pixels mapped outside the current crop are excluded from scoring for both methods. No threshold or score formula changed.

| method | scoreable / all | abstentions | mean cheek IoU | mean ring IoU | grayscale flags | RGB-relative flags |
|---|---:|---:|---:|---:|---:|---:|
| ECC | 672 / 674 | 2 | 0.5537 | 0.6620 | 124 | 289 |
| landmark similarity | 672 / 674 | 2 | 0.6162 | 0.7151 | 112 | 279 |

Both methods were scoreable on the same 672 pairs, so the shared-scoreable counts are identical to the all-input counts above. Landmark similarity improved cheek overlap on 423 pairs, worsened it on 203, and left it unchanged on 46. For ring overlap, it improved 444 pairs, worsened 209, and left 19 unchanged. The two abstentions remained explicit and unchanged.

By lighting pair, the grayscale/RGB flag counts were: `q-r` ECC 11/32 versus similarity 9/26; `q-s` 14/34 versus 14/34; `r-s` 14/15 versus 15/19; `t-u` 22/47 versus 15/42; `t-v` 41/66 versus 38/69; `u-v` 20/49 versus 17/46; `w-x` 1/33 versus 3/31; and `y-z` 1/13 versus 1/12. These are apparent changes under different capture conditions, not false-positive rates: MUCT has no verified genuine skin-change labels, and subjects repeat across pairs. The higher IoU and lower aggregate flag counts are descriptive evidence that landmark similarity may help this comparison, not proof that it causes fewer erroneous alerts.

The comparison artifacts are `muct_alignment_comparison_scores.parquet`, `muct_alignment_comparison_report.json`, and `muct_alignment_comparison_checks.json`. Photos, landmarks, and all generated artifacts remain local and ignored.

## Spot-level alignment experiment

This is a synthetic geometry experiment, not a MUCT spot-accuracy evaluation. MUCT supplies face geometry but no verified spot labels. The question is whether a local landmark map can locate a small spot more accurately than the existing whole-face landmark similarity transform.

Reproduce it with:

```bash
PYTHONPATH=src .venv/bin/python -m skin_change_benchmark.cli \
  --mode spot \
  --muct-root data/muct_raw \
  --output data/spot_eval
```

The baseline keeps the existing whole-face similarity transform and anchor IDs `(0, 4, 8, 12, 16, 21, 26, 27, 30, 33, 36, 45)`. The local method uses the fixed cheek triangle `(39, 48, 59)`, selected from the existing cheek geometry before evaluating results. For each reference spot, it stores barycentric coordinates relative to those three vertices and reconstructs the point from the same IDs in the transformed image. A triangle is rejected if landmarks are missing, degenerate, flipped, or produce an out-of-image prediction. The synthetic spot is not passed to either transform fit.

The base geometry is the first sorted row in local `muct76-opencv.csv`. Three fixed interior barycentric positions are evaluated under 24 examples each of global shift, global rotation/scale, and a smooth nonlinear local displacement field. Targets are generated directly by those independently defined transformations, rather than by the local method. Spot radius is fixed at 4 pixels, so relative errors are error/radius.

Observed results (72 examples per method; all predictions, no abstentions):

| transform | whole-face median / p90 px | local median / p90 px | whole-face median / p90 radius | local median / p90 radius |
|---|---:|---:|---:|---:|
| global shift | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| global rotation + scale | 0.00003 / 0.00006 | 0.00003 / 0.00003 | 0.000008 / 0.000015 | 0.000008 / 0.000008 |
| smooth local distortion | 18.314 / 19.337 | **1.234 / 1.501** | 4.579 / 4.834 | **0.308 / 0.375** |

The local method therefore adds no benefit on the global controls, where both methods recover the exact similarity transform, but substantially reduces spot-position error under this particular smooth local distortion. This supports the narrower hypothesis that local mapping can help when motion is nonlinear within the face; it does not establish performance on real photographs, real spots, occlusion, or genuine skin change. The distortion field and triangle are our controlled hypotheses, not learned estimates. Results are in `data/spot_eval/spot_report.json` and row-level values in `spot_scores.parquet`; these generated artifacts and MUCT files remain local and ignored.

## MediaPipe spot tracking on real MUCT photos

This follow-up uses real MUCT camera-A face photographs but simulated spots and simulated capture changes. It tests whether automatic landmark detection changes the spot-localization result; it is not a longitudinal or real-skin-change evaluation. One image was selected per subject using the fixed rule “first 30 sorted camera-A q-lighting, no-glasses files, one per subject.” A fixed seed (`20261205`) perturbs the spot’s fixed interior barycentric weights slightly per subject. The spot is a 5-pixel dark disk placed using the reference-image landmarks. The known target is generated directly from the applied image transformation and is never supplied to either alignment method.

MediaPipe Face Landmarker was run locally on both the reference and transformed images. The fixed local triangle was `(234, 61, 132)`, chosen before evaluation as a broad image-left cheek triangle. The fixed whole-face anchors were `(10, 54, 93, 127, 132, 234, 263, 323, 356, 454)`, selected before evaluation to span non-cheek face geometry. Both methods received the same detected landmark arrays and only the reference spot position. Conditions were lighting only, global shift, global rotation/scale, smooth local distortion, lighting plus global shift, and lighting plus smooth local distortion. Lighting changes preserve the underlying spot appearance; geometric cases transform the image containing the spot.

The reproducible command is:

```bash
mkdir -p data/models && curl -L --fail \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  -o data/models/face_landmarker.task && \
PYTHONPATH=src .venv/bin/python -m skin_change_benchmark.cli \
  --mode real-spot \
  --muct-root data/muct_raw \
  --face-landmarker-model data/models/face_landmarker.task \
  --output data/real_spot_eval
```

Observed results (30 subjects per condition; all 30 cases were shared-scoreable for both methods):

| condition | whole-face median / p90 px | local median / p90 px | whole-face / local p90 spot radii |
|---|---:|---:|---:|
| lighting only | 0.498 / 1.019 | **0.450 / 0.882** | 0.204 / **0.176** |
| global shift | 0.591 / **0.898** | 0.528 / 1.087 | **0.180** / 0.217 |
| global rotation + scale | 0.670 / 1.311 | **0.568 / 1.200** | 0.262 / **0.240** |
| smooth local distortion | 2.954 / 3.716 | **0.911 / 1.551** | 0.743 / **0.310** |
| lighting + global shift | 0.621 / **1.130** | 0.648 / 1.155 | **0.226** / 0.231 |
| lighting + smooth distortion | 3.063 / 3.627 | **0.997 / 1.599** | 0.725 / **0.320** |

There were zero face-detection failures and zero mapping abstentions in this run; coverage was 30/30 for every method and condition. Local mapping clearly helped in both smooth-distortion conditions and was slightly better by median error in several global controls, but whole-face had marginally better p90 error for global shift and lighting plus global shift. These are descriptive results on real face photos with simulated spots and capture changes. They support testing local mapping under nonlinear motion, but do not claim real longitudinal accuracy, real spot-tracking accuracy, or detection of genuine skin changes. Aggregate output is `data/real_spot_eval/real_spot_report.json` and row-level output is `real_spot_scores.parquet`; the model, photos, landmarks, and generated outputs remain local and ignored.
