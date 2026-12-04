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
