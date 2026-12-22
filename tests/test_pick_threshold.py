"""Threshold picking with made-up F1 curves (no model or dataset needed)."""
import numpy as np
import pytest
import yaml

from scripts.pick_threshold import best_threshold, check_val_is_not_test, rows_at, to_markdown

X = np.linspace(0, 1, 1000)


def hill(peak, height=0.6):
    """A fake F1 curve: a smooth hill with its top at `peak`."""
    return height * np.exp(-((X - peak) ** 2) / 0.05)


def test_picks_the_top_of_the_hill():
    conf, f1 = best_threshold(X, np.array([hill(0.25)]))
    assert conf == pytest.approx(0.25, abs=0.005)
    assert 0.5 < f1 <= 0.6


def test_every_class_counts_equally():
    conf, _ = best_threshold(X, np.array([hill(0.3), hill(0.5)]))
    assert conf == pytest.approx(0.4, abs=0.005)


def test_a_lucky_spike_is_ignored():
    curve = hill(0.25)
    curve[800] = 1.0  # one jagged point far away from the hill
    conf, _ = best_threshold(X, np.array([curve]))
    assert conf == pytest.approx(0.25, abs=0.01)


def test_no_correct_detection_is_an_error_not_a_number():
    with pytest.raises(ValueError, match="no threshold"):
        best_threshold(X, np.zeros((4, 1000)))


def test_rows_and_markdown():
    p, r = np.full((2, 1000), 0.5), np.full((2, 1000), 0.25)
    rows = rows_at(X, p, r, 2 * p * r / (p + r), [0.15, 0.243])
    assert [row["confidence"] for row in rows] == [0.15, 0.243]
    assert rows[0]["precision"] == 0.5 and rows[0]["f1"] == pytest.approx(1 / 3)
    assert "| **0.243** | 0.500 | 0.250 | 0.333 |" in to_markdown(rows, 0.243, "t")


def write_yaml(tmp_path, val, test):
    for name, images in (("val", val), ("test", test)):
        (tmp_path / f"{name}.txt").write_text("\n".join(f"/data/{i}" for i in images) + "\n")
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump({"path": str(tmp_path), "val": "val.txt", "test": "test.txt"}))
    return path


def test_separate_val_and_test_are_accepted(tmp_path):
    assert check_val_is_not_test(write_yaml(tmp_path, ["a.jpg", "b.jpg"], ["c.jpg"])) == 2


def test_val_that_contains_test_images_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Never tune on test"):
        check_val_is_not_test(write_yaml(tmp_path, ["a.jpg", "b.jpg"], ["b.jpg"]))
