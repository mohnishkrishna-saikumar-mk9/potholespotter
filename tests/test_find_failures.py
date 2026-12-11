"""Failure matching logic, with hand-made boxes (no model)."""
from scripts.find_failures import NAMES, iou, match, pick_failures, yolo_to_xyxy
from src.config import CLASS_NAMES


def test_iou_basics():
    a = (0, 0, 10, 10)
    assert iou(a, a) == 1.0
    assert iou(a, (20, 20, 30, 30)) == 0.0
    assert abs(iou(a, (5, 0, 15, 10)) - 50 / 150) < 1e-9  # half overlap: 50 / (100 + 100 - 50)


def test_yolo_to_xyxy():
    assert yolo_to_xyxy(0.5, 0.5, 0.5, 0.5, 640, 480) == (160.0, 120.0, 480.0, 360.0)


def test_match_finds_misses_and_false_alarms():
    gt = [(3, (0, 0, 10, 10)), (0, (50, 50, 60, 60))]
    pred = [(3, 0.9, (1, 1, 10, 10)),      # matches the pothole
            (1, 0.8, (50, 50, 60, 60)),    # right place, WRONG class -> false alarm, crack missed
            (3, 0.4, (100, 100, 110, 110))]  # nothing there -> false alarm
    matched, missed, fa = match(gt, pred)
    assert matched == [0] and missed == [1] and sorted(fa) == [1, 2]


def test_one_real_box_is_matched_only_once():
    gt = [(3, (0, 0, 10, 10))]
    pred = [(3, 0.9, (0, 0, 10, 10)), (3, 0.8, (0, 0, 10, 10))]  # duplicate box
    matched, missed, fa = match(gt, pred)
    assert matched == [0] and fa == [1] and missed == []


def test_pick_failures_mixes_misses_and_false_alarms():
    rows = [{"image": f"m{i}", "missed": 5 - i, "false_alarms": 0} for i in range(5)]
    rows += [{"image": f"f{i}", "missed": 0, "false_alarms": 5 - i} for i in range(5)]
    chosen = pick_failures(rows, 4)
    assert [r["image"] for r in chosen] == ["m0", "m1", "f0", "f1"]


def test_names_match_config():
    assert NAMES == list(CLASS_NAMES.values())
