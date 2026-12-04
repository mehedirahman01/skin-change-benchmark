import csv

from skin_change_benchmark.muct import _parse_name, build_pairs


def test_muct_filename_parser():
    assert _parse_name(type("P", (), {"stem": "i123qa-mg", "name": "i123qa-mg.jpg"})()) == {
        "subject": "123", "lighting": "q", "camera": "a", "glasses": "g", "filename": "i123qa-mg.jpg"
    }


def test_pairing_is_same_subject_same_glasses_and_different_lighting(tmp_path):
    photo_dir = tmp_path / "jpg"; photo_dir.mkdir()
    names = ["i001qa-fn.jpg", "i001ra-fn.jpg", "i001sa-fn.jpg", "i001qa-fg.jpg", "i002qa-mn.jpg", "i002ra-mn.jpg"]
    for name in names: (photo_dir / name).touch()
    csv_path = tmp_path / "muct76-opencv.csv"
    fields = ["name", "tag"] + [item for i in range(76) for item in (f"x{i:02d}", f"y{i:02d}")]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for name in names:
            row = {field: "100" for field in fields}; row["name"] = name.removesuffix(".jpg"); row["tag"] = "0000"; writer.writerow(row)
    pairs = build_pairs(photo_dir, csv_path)
    assert len(pairs) == 4  # 3 pairs for i001/no-glasses and 1 for i002/no-glasses
    assert all(p["camera"] == "a" and p["subject_id"] in {"001", "002"} for p in pairs)
    assert all(p["glasses"] == "n" and p["lighting_a"] != p["lighting_b"] for p in pairs)
