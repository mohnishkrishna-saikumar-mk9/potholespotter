"""Video processing with a tiny generated video and a fake detector (no model needed)."""
import cv2
import numpy as np
import pytest

import src.detector as detector
import src.video as video
from src.detector import Detection


def make_video(path, n_frames=12, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for _ in range(n_frames):
        w.write(np.full((48, 64, 3), 128, np.uint8))
    w.release()


def test_frames_to_process():
    assert video.frames_to_process(12, 5) == [0, 5, 10]
    with pytest.raises(ValueError):
        video.frames_to_process(10, 0)


def test_process_video_every_nth_frame(tmp_path, monkeypatch):
    src = tmp_path / "in.avi"
    make_video(src)
    calls = []

    def fake_detect(model, frame, conf):
        calls.append(1)
        return [Detection(3, 0.9, (0, 0, 32, 24))]  # a pothole on a quarter of the frame

    monkeypatch.setattr(detector, "detect", fake_detect)
    res = video.process_video(None, src, tmp_path / "out", frame_step=5)
    assert len(calls) == 3 and [f for f, _ in res.frames] == [0, 5, 10]
    assert res.n_frames == 12 and res.output_path.exists()
    assert res.score == pytest.approx(25.0)  # 100 - 100 * 3 * 0.25
    assert len(res.all_detections) == 3


def test_too_long_video_rejected(tmp_path):
    src = tmp_path / "in.avi"
    make_video(src, n_frames=30, fps=10)  # 3 seconds
    with pytest.raises(ValueError, match="limit"):
        video.process_video(None, src, tmp_path / "out", max_seconds=2)


def test_weak_boxes_warn_but_do_not_change_the_score(tmp_path, monkeypatch):
    src = tmp_path / "in.avi"
    make_video(src)
    weak = Detection(3, 0.2, (0, 0, 32, 24))
    monkeypatch.setattr(detector, "detect", lambda model, frame, conf: [weak])
    res = video.process_video(None, src, tmp_path / "out", conf=0.35, frame_step=5)
    assert res.score == 100.0 and res.all_detections == []  # not scored, not in the CSV
    assert res.uncertain_counts == [1, 1, 1]
    assert "3 of 3" in res.warning
