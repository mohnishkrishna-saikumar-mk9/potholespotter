"""evaluate.py table logic, with fake Ultralytics outputs (no model, no data)."""
from scripts.evaluate import build_rows, save, to_markdown

FAKE_SUMMARY = [
    {"Class": "longitudinal_crack", "Images": 50, "Instances": 80, "Box-P": 0.61, "Box-R": 0.52,
     "Box-F1": 0.56, "mAP50": 0.55, "mAP75": 0.30, "mAP50-95": 0.28},
    {"Class": "pothole", "Images": 20, "Instances": 25, "Box-P": 0.70, "Box-R": 0.40,
     "Box-F1": 0.51, "mAP50": 0.48, "mAP75": 0.25, "mAP50-95": 0.22},
]
FAKE_RESULTS = {"metrics/precision(B)": 0.655, "metrics/recall(B)": 0.46,
                "metrics/mAP50(B)": 0.515, "metrics/mAP50-95(B)": 0.25, "fitness": 0.3}


def test_rows_have_every_class_plus_all():
    rows = build_rows(FAKE_SUMMARY, FAKE_RESULTS)
    assert [r["class"] for r in rows] == ["longitudinal_crack", "pothole", "all"]
    assert rows[1]["recall"] == 0.40 and rows[1]["mAP50"] == 0.48
    assert rows[-1]["instances"] == 105 and rows[-1]["mAP50"] == 0.515


def test_markdown_shows_exact_values(tmp_path):
    rows = build_rows(FAKE_SUMMARY, FAKE_RESULTS)
    md = to_markdown(rows, "test")
    assert "| pothole | 20 | 25 | 0.700 | 0.400 | 0.480 | 0.220 |" in md
    save(rows, tmp_path, "run", "test")
    assert (tmp_path / "run.csv").read_text().splitlines()[0] == "class,images,instances,precision,recall,mAP50,mAP50-95"
