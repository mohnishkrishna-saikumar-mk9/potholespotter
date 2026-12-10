"""Tests for the label-parsing helpers in profile_dataset.py. No real dataset needed."""
from pathlib import Path

from scripts.profile_dataset import parse_yolo_line, read_voc, split_of, yolo_label_for


def test_parse_valid_yolo_line():
    assert parse_yolo_line("3 0.5 0.4 0.2 0.1") == (3, 0.5, 0.4, 0.2, 0.1)


def test_parse_rejects_polygon_and_garbage():
    assert parse_yolo_line("0 0.1 0.1 0.2 0.2 0.3 0.3") is None  # 7 values = polygon, not a box
    assert parse_yolo_line("pothole 0.5 0.5 0.1 0.1") is None    # class must be a number
    assert parse_yolo_line("") is None


def test_label_path_swaps_images_for_labels():
    img = Path("data/train/images/India_000001.jpg")
    assert yolo_label_for(img) == Path("data/train/labels/India_000001.txt")


def test_split_detection():
    root = Path("ds")
    assert split_of(Path("ds/valid/images/a.jpg"), root) == "valid"
    assert split_of(Path("ds/images/a.jpg"), root) == "(no split)"


def test_read_voc(tmp_path):
    xml = tmp_path / "a.xml"
    xml.write_text(
        "<annotation><object><name>pothole</name>"
        "<bndbox><xmin>10</xmin><ymin>20</ymin><xmax>110.0</xmax><ymax>220</ymax></bndbox>"
        "</object></annotation>"
    )
    assert read_voc(xml) == [("pothole", 10, 20, 110, 220)]
