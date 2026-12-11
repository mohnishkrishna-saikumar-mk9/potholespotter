"""CSV report: right columns, one row per detection (SPEC Section 8)."""
import csv
import io

from src.detector import Detection
from src.report import CSV_COLUMNS, count_by_class, summary, to_csv, to_rows

DETS = [Detection(3, 0.91, (10, 20, 110, 220)), Detection(0, 0.5, (0, 0, 5, 5))]


def test_csv_columns_and_one_row_per_detection():
    rows = to_rows([(0, DETS), (5, DETS[:1]), (10, [])])
    parsed = list(csv.DictReader(io.StringIO(to_csv(rows))))
    assert list(parsed[0].keys()) == CSV_COLUMNS
    assert len(parsed) == 3  # 2 + 1 + 0 detections
    assert parsed[0]["class"] == "pothole" and parsed[2]["frame"] == "5"


def test_empty_report_has_header_only():
    assert to_csv(to_rows([])).strip() == ",".join(CSV_COLUMNS)


def test_counts_list_all_classes():
    counts = count_by_class(DETS)
    assert counts == {"longitudinal_crack": 1, "transverse_crack": 0, "alligator_crack": 0, "pothole": 1}


def test_summary():
    s = summary(DETS, 64.0)
    assert s["total"] == 2 and s["band"] == "Fair" and s["score"] == 64.0
