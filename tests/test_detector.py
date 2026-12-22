"""Detector helpers that don't need the real model."""
import numpy as np

import src.detector as detector
from src.detector import Detection, draw, to_detections


def test_to_detections_sorted_by_confidence():
    xyxy = np.array([[0, 0, 10, 10], [5, 5, 50, 50]], dtype=np.float32)
    dets = to_detections(xyxy, np.array([0.0, 3.0]), np.array([0.4, 0.8]))
    assert [d.class_name for d in dets] == ["pothole", "longitudinal_crack"]
    assert dets[0].box == (5.0, 5.0, 50.0, 50.0)


def test_draw_does_not_change_input():
    img = np.zeros((100, 100, 3), np.uint8)
    out = draw(img, [Detection(3, 0.9, (10, 10, 60, 60))])
    assert img.sum() == 0 and out.sum() > 0


def test_weak_boxes_are_split_off_with_one_model_run(monkeypatch):
    calls = []

    def fake_detect(model, image, conf):
        calls.append(conf)
        return [d for d in (Detection(3, p, (0, 0, 9, 9)) for p in (0.9, 0.35, 0.2, 0.05)) if d.confidence >= conf]

    monkeypatch.setattr(detector, "detect", fake_detect)
    sure, unsure = detector.detect_with_uncertain(None, None, conf=0.35)
    assert [d.confidence for d in sure] == [0.9, 0.35]  # exactly at the threshold counts as sure
    assert [d.confidence for d in unsure] == [0.2] and calls == [0.15]

    sure, unsure = detector.detect_with_uncertain(None, None, conf=0.1)  # threshold below 0.15: no weak band
    assert [d.confidence for d in sure] == [0.9, 0.35, 0.2] and unsure == []
