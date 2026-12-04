# Skin Change Benchmark

This first milestone is a small, CPU-friendly, reproducible benchmark for a future skincare tracker. It generates synthetic 64×64 RGB skin-like patches, creates paired reference/current images, writes Parquet manifests, checks them with DuckDB, and evaluates two baselines: raw pixel difference and an estimated-alignment contrast score. No downloads, accounts, API keys, or GPU are needed.

## Setup and one-command run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m skin_change_benchmark.cli
pytest
```

The command writes ignored artifacts under `data/generated/`: `images/`, `manifests/`, `results/pair_scores.parquet`, `results/example_failures.parquet`, `results/report.json`, and DuckDB validation output. Original patch IDs are split before pair generation, so all variants of a patch stay together. The same seed and deterministic generation make reruns byte-for-byte reproducible.

## How to read the result

`false_change_rate` is the share of no-change test pairs incorrectly called changed. `detection_rate` is the share of simulated-change pairs detected. `scoreable` is the share for which estimated alignment returned a usable score. Thresholds are selected on validation only; the reported test numbers are held out. The transform breakdown helps show whether lighting or 2-D geometry is driving failures. `example_failures.parquet` contains test mistakes to inspect.

The known synthetic mark box is used to isolate the comparison problem. The baseline still estimates alignment with OpenCV ECC; the known transform is not used for scoring. A transformed 2-D image is labeled as a simulation: it does not reproduce occlusion or all effects of a real viewpoint change.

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
