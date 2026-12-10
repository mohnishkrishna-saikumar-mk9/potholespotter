"""BharatPotHole -> our class IDs. Known inputs must give the EXACT expected YOLO line (SPEC Section 8)."""
from scripts.convert_bharatpothole import convert_dataset, convert_label_text, convert_line


def test_box_is_remapped_from_0_to_3():
    assert convert_line("0 0.5 0.4 0.2 0.1") == "3 0.500000 0.400000 0.200000 0.100000"


def test_polygon_becomes_enclosing_box():
    # A rectangle-ish outline with corners x in [0.1, 0.3], y in [0.2, 0.6]
    polygon = "0 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6"
    assert convert_line(polygon) == "3 0.200000 0.400000 0.200000 0.400000"


def test_polygon_points_outside_image_are_clipped():
    # Roboflow can export points slightly outside 0-1; the box must stay inside the image.
    assert convert_line("0 -0.1 0.5 0.4 0.5 0.4 1.2") == "3 0.200000 0.750000 0.400000 0.500000"


def test_unknown_class_and_broken_lines_are_skipped():
    assert convert_line("1 0.5 0.5 0.1 0.1") is None   # not the pothole class -> don't guess
    assert convert_line("0 0.5 0.5 0.1") is None        # too few values
    assert convert_line("0 0.1 0.2 0.3") is None        # odd number of polygon values
    assert convert_line("0 0.5 0.5 0.0 0.1") is None    # zero-width box
    assert convert_line("") is None


def test_label_file_counts():
    lines, stats = convert_label_text("0 0.5 0.5 0.1 0.1\n0 0.1 0.1 0.2 0.1 0.2 0.2\n\n7 0.5 0.5 0.1 0.1\n")
    assert len(lines) == 2
    assert stats == {"box": 1, "polygon": 1, "skipped": 1}


def test_convert_dataset_end_to_end(tmp_path):
    src = tmp_path / "BharatPotHole" / "train"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir(parents=True)
    (src / "images" / "f1.jpg").write_bytes(b"fake")
    (src / "labels" / "f1.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (src / "images" / "f2.jpg").write_bytes(b"fake")  # background image, no label file

    out = tmp_path / "out"
    stats = convert_dataset(tmp_path, out)

    assert (out / "train" / "labels" / "f1.txt").read_text() == "3 0.500000 0.500000 0.200000 0.200000\n"
    assert (out / "train" / "labels" / "f2.txt").read_text() == ""  # empty label = "no pothole here"
    assert stats["images"] == 2 and stats["box"] == 1
    assert "pothole" in (out / "data.yaml").read_text()
