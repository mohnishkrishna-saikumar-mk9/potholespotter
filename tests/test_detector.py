"""Detector helpers that don't need the real model."""
import numpy as np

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
