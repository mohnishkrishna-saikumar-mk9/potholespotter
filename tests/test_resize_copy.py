"""resize_copy: images shrink with aspect ratio kept, labels are copied unchanged."""
import cv2
import numpy as np

from scripts.resize_copy import resize_copy, resized_size


def test_resized_size_keeps_aspect_and_never_enlarges():
    assert resized_size(4040, 2035) == (640, 322)   # huge Norway photo
    assert resized_size(600, 600) == (600, 600)     # already small: untouched
    assert resized_size(1024, 1024) == (640, 640)


def test_resize_copy_end_to_end(tmp_path):
    src = tmp_path / "ds" / "train"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir(parents=True)
    cv2.imwrite(str(src / "images" / "big.jpg"), np.zeros((1000, 2000, 3), np.uint8))
    cv2.imwrite(str(src / "images" / "small.jpg"), np.zeros((300, 400, 3), np.uint8))
    (src / "labels" / "big.txt").write_text("3 0.5 0.5 0.1 0.1\n")

    counts = resize_copy(tmp_path / "ds", tmp_path / "out", ["train"])

    out = tmp_path / "out" / "train"
    assert cv2.imread(str(out / "images" / "big.jpg")).shape[:2] == (320, 640)
    assert cv2.imread(str(out / "images" / "small.jpg")).shape[:2] == (300, 400)
    assert (out / "labels" / "big.txt").read_text() == "3 0.5 0.5 0.1 0.1\n"  # fractions: no change needed
    assert counts == {"resized": 1, "copied": 1}
