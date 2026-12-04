# Skin Change Benchmark

This project is a CPU-friendly, reproducible benchmark for a future skincare tracker. It generates synthetic 64×64 RGB skin-like patches, creates paired reference/current images, writes Parquet manifests, checks them with DuckDB, and evaluates raw pixel difference, the original grayscale contrast score, and a lighting-aware RGB-relative contrast hypothesis. No downloads, accounts, API keys, or GPU are needed.

## Setup and one-command run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m skin_change_benchmark.cli --mode research --output data/research_current --fresh-output data/research_fresh --patches 30
pytest
```

The command writes ignored artifacts under `data/generated/`: `images/`, `manifests/`, `results/pair_scores.parquet`, `results/example_failures.parquet`, `results/report.json`, and DuckDB validation output. Original patch IDs are split before pair generation, so all variants of a patch stay together. The same seed and deterministic generation make reruns byte-for-byte reproducible.

## How to read the result

`false_change_rate` is the share of no-change test pairs incorrectly called changed. `detection_rate` is the share of simulated-change pairs detected. `scoreable` is the share for which estimated alignment returned a usable score. Thresholds are selected on validation only; the reported test numbers are held out. The transform breakdown helps show whether lighting or 2-D geometry is driving failures. `example_failures.parquet` contains test mistakes to inspect.

The known synthetic mark box is used to isolate the comparison problem. The baseline still estimates alignment with OpenCV ECC; the known transform is not used for scoring. The original score is the absolute change in grayscale mark-vs-ring contrast. The alternative computes per-channel `(nearby_skin - mark) / nearby_skin` and compares that vector between images, so uniform channel-wise brightness changes should cancel when the ring and mark share illumination. A shadow crossing the mark violates that assumption: the ring may be lit differently from the mark, so normalization can hide a real change or create a false one.

## Research milestone: lighting-aware comparison

The reproducible command above runs two experiments and then evaluates a fresh synthetic set generated from new base patches. Experiment A keeps the raw-pixel and original contrast scores and compares their legacy validation-median thresholds with thresholds selected to target at most 10% validation false alerts. Experiment B adds the lighting-aware RGB-relative score. All thresholds are selected on the current validation split and frozen before the fresh test split is scored. See `data/research_current/results/research_report.json` and `comparison_table.parquet` for overall, shared-scoreable, and per-transform results; `research_failures.parquet` contains failure examples.

The threshold/score design is an explicit hypothesis informed by the benchmark's existing failures: local normalization should help exposure and color casts, but is not expected to solve directional or crossing shadows. The synthetic generator and ECC alignment are project hypotheses, not claims sourced from a paper. DPR is the planned source for broader synthetic relighting, and BecomingLit is the planned real-lighting/viewpoint test; neither is ingested in this milestone.

See [`RESEARCH_NOTE.md`](RESEARCH_NOTE.md) for the comparison table, threshold rationale, fresh-set result, and one inspected failure.

The MUCT cheek-alignment diagnostic is run with `--mode muct-diagnostic` using the same MUCT and synthetic-report arguments. It reports pre/post cheek and ring IoU plus descriptive flag rates by overlap group without changing the existing scores, frozen thresholds, or abstentions.

The landmark-alignment comparison is run with `--mode muct-comparison`; it compares the existing ECC path with a fixed-anchor similarity transform while keeping the same cheek/ring masks, formulas, and frozen thresholds. See `RESEARCH_NOTE.md` for the anchors, source-validity masking, aggregate results, and lighting-pair breakdown.

## MUCT real-photograph transfer test

The spot-level benchmark uses `--mode spot` for synthetic geometry and `--mode real-spot` for real MUCT camera-A photos with simulated spots and capture changes. The real-photo mode requires the local MediaPipe Face Landmarker model; see `RESEARCH_NOTE.md` for the exact command and interpretation. Neither mode establishes real longitudinal skin-change accuracy.

The next exploratory milestone uses only the official MUCT camera-A photo and landmark archives. MUCT camera A is frontal; filename parsing pairs the same subject and glasses status across every unordered pair of available lighting IDs. The landmark loader uses `muct76-opencv.csv` to crop and normalize each face, then applies the same OpenCV ECC alignment and both score formulas to a shared representative inner-cheek region. Run it with the command in `RESEARCH_NOTE.md` after downloading the two requested archives into `data/muct_raw/`.

MUCT has no dark-mark labels. A flagged pair means an apparent change under different capture conditions in this representative cheek region. This experiment cannot establish dark-mark tracking accuracy or real skin-change detection over weeks. Photos, landmarks, and generated outputs are local and ignored; only code, documentation, and aggregate results belong in the repository.

This benchmark measures controlled simulations only. It does not establish accuracy on real skin changes.

## Future datasets

- **[DPR](https://zhhoper.github.io/version_0/dpr.html)** — Test whether
  the comparison stays stable when the same portrait is synthetically
  relit.
- **[BecomingLit](https://github.com/jonathsch/becominglit-dataset)** —
  Test how the comparison handles real captures under different lighting
  and camera viewpoints, subject to dataset access.

The current benchmark uses OpenCV ECC to align synthetic image pairs
before comparing them. These datasets would help evaluate whether the
comparison generalizes to portrait photos. Tracking actual skin changes
over time would require a separate evaluation with longitudinal photos.
