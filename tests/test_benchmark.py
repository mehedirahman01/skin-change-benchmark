import json, subprocess, sys

def run(out, patches=10):
    return subprocess.run([sys.executable,"-m","skin_change_benchmark.cli","--output",str(out),"--patches",str(patches)],check=True,capture_output=True,text=True)

def test_split_has_no_patch_leakage(tmp_path):
    run(tmp_path/"a", 10); checks=json.loads((tmp_path/"a"/"results"/"checks.json").read_text()); assert checks["split_leakage"] == 0

def test_reproducible_manifests_and_scores(tmp_path):
    run(tmp_path/"a", 10); run(tmp_path/"b", 10)
    for rel in ["manifests/patches.parquet","manifests/pairs.parquet","results/pair_scores.parquet","results/report.json"]:
        assert (tmp_path/"a"/rel).read_bytes() == (tmp_path/"b"/rel).read_bytes()
