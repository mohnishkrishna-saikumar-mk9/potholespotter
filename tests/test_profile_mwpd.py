"""Finding RDD2022 images and look-alike pictures in the wet-pothole dataset (no datasets needed)."""
import cv2
import numpy as np

from scripts.profile_mwpd import MAX_DISTANCE, name_pattern, nearest, picture_hash, rdd_stem


def test_rdd_names_are_recognised():
    # Real naming styles from the dataset: RDD2022 images carry the country twice, MWPD images a Roboflow hash.
    assert rdd_stem("India_India_000123.jpg") == "India_000123"
    assert rdd_stem("Japan_Japan_012345.jpg") == "Japan_012345"
    assert rdd_stem("Japan_img-12_jpg.rf.0a1b.jpg") is None
    assert rdd_stem("Japan_n12_png.rf.0a1b.jpg") is None


def test_name_pattern_groups_numbered_files():
    assert name_pattern("rain_001.jpg") == name_pattern("rain_999.jpg") == "rain_#"


def test_picture_hash_finds_a_resized_copy_but_not_another_picture():
    rng = np.random.default_rng(0)
    photo, other = (cv2.resize(rng.integers(0, 256, (12, 12, 3), np.uint8), (640, 640)) for _ in range(2))
    copy = cv2.resize(photo, (400, 400), interpolation=cv2.INTER_AREA)
    pool = np.array([picture_hash(other), picture_hash(photo)])
    dist, index = nearest(np.array([picture_hash(copy)]), pool)
    assert index[0] == 1 and dist[0] <= MAX_DISTANCE
    assert nearest(np.array([picture_hash(other)]), pool[1:])[0][0] > MAX_DISTANCE
