import json, subprocess, sys

def run(out, patches=10):
    return subprocess.run([sys.executable,"-m","skin_change_benchmark.cli","--output",str(out),"--patches",str(patches)],check=True,capture_output=True,text=True)

def test_split_has_no_patch_leakage(tmp_path):
    run(tmp_path/"a", 10); checks=json.loads((tmp_path/"a"/"results"/"checks.json").read_text()); assert checks["split_leakage"] == 0

def test_reproducible_manifests_and_scores(tmp_path):
    run(tmp_path/"a", 10); run(tmp_path/"b", 10)
    for rel in ["manifests/patches.parquet","manifests/pairs.parquet","results/pair_scores.parquet","results/report.json"]:
        assert (tmp_path/"a"/rel).read_bytes() == (tmp_path/"b"/rel).read_bytes()

def test_fresh_research_set_is_split_safe_and_thresholds_are_frozen(tmp_path):
    subprocess.run([sys.executable,"-m","skin_change_benchmark.cli","--mode","research","--output",str(tmp_path/"current"),"--fresh-output",str(tmp_path/"fresh"),"--patches","10"],check=True,capture_output=True,text=True)
    checks=json.loads((tmp_path/"current"/"results"/"research_checks.json").read_text())
    report=json.loads((tmp_path/"current"/"results"/"research_report.json").read_text())
    assert checks == {"fresh_duplicate_pair_ids": 0, "fresh_split_leakage": 0, "fresh_missing_images": 0}
    assert report["threshold_selection_validation_only"] is True
    assert report["thresholds_frozen_before_fresh_test"] is True
    assert report["seed_current"] != report["seed_fresh"]
