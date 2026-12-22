"""Health score rules from SPEC 6.1 / Section 8, checked with small fake detections."""
import pytest

from src.detector import Detection
from src.scoring import band, damage, health_score, image_warning, video_score, video_warning

W, H = 1000, 1000  # 1,000,000 px image -> easy fractions


def box(cls, side):
    """A square box of `side` pixels."""
    return Detection(cls, 0.9, (0.0, 0.0, float(side), float(side)))


def test_empty_road_scores_100():
    assert health_score([], W, H) == 100.0


def test_large_pothole_scores_lower_than_small_crack():
    assert health_score([box(3, 400)], W, H) < health_score([box(0, 100)], W, H)


def test_pothole_counts_more_than_same_size_crack():
    assert health_score([box(3, 200)], W, H) < health_score([box(0, 200)], W, H)


def test_more_damage_means_lower_score():
    one = health_score([box(2, 200)], W, H)
    two = health_score([box(2, 200), box(2, 200)], W, H)
    assert two < one


def test_never_below_zero():
    assert health_score([box(3, 1000)] * 10, W, H) == 0.0


def test_damage_formula():
    # pothole covering 10% of the image: weight 3 x 0.10 = 0.30
    d = Detection(3, 0.9, (0, 0, 1000, 100))
    assert damage([d], W, H) == pytest.approx(0.30)
    assert health_score([d], W, H) == pytest.approx(70.0)


def test_bands():
    assert band(100)[0] == "Good" and band(80)[0] == "Good"
    assert band(79.9)[0] == "Fair" and band(50)[0] == "Fair"
    assert band(49.9)[0] == "Poor" and band(0)[0] == "Poor"


def test_video_score_is_average():
    assert video_score([100, 50]) == 75
    assert video_score([]) == 100.0


def test_image_warning_needs_many_weak_boxes():
    assert image_warning(0) is None and image_warning(2) is None
    assert "Uncertain" in image_warning(3) and "3 weak" in image_warning(3)


def test_video_warning_counts_frames_not_boxes():
    assert video_warning([]) is None
    assert video_warning([50, 0, 0, 0, 0]) is None  # one messy frame of five is under a quarter
    assert "1 of 4" in video_warning([1, 0, 0, 0])  # exactly a quarter
