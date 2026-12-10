"""Tests for the India split. Uses a tiny fake RDD2022 folder, no real data."""
from pathlib import Path

import yaml

from scripts import convert_bharatpothole, make_india_split
from scripts.make_india_split import country_of, make_splits, split_train_val
from src.config import CLASS_NAMES


def test_country_from_file_name():
    assert country_of("India_000123.jpg") == "India"
    assert country_of(Path("x/train/images/United_States_000394.jpg")) == "United_States"
    assert country_of("China_Drone_000521.jpg") == "China_Drone"
    assert country_of("weird.jpg") == "unknown"


def test_split_is_reproducible_and_disjoint():
    imgs = [Path(f"India_{i:06d}.jpg") for i in range(100)]
    tr1, va1 = split_train_val(imgs, 0.1, seed=42)
    tr2, va2 = split_train_val(list(reversed(imgs)), 0.1, seed=42)  # input order must not matter
    assert (tr1, va1) == (tr2, va2)
    assert len(va1) == 10 and len(tr1) == 90
    assert not set(tr1) & set(va1)  # no image in both -> no leakage


def test_class_names_match_config():
    # Scripts carry their own copy of the names (Kaggle only gets one file); they must never drift.
    ours = list(CLASS_NAMES.values())
    assert make_india_split.NAMES == ours
    assert convert_bharatpothole.OUR_NAMES == ours


def _fake_rdd(root: Path) -> None:
    for split, names in {"train": [f"India_{i:06d}" for i in range(20)] + [f"Japan_{i:06d}" for i in range(20)],
                         "val": ["India_900000", "India_900001", "Norway_000001"]}.items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for n in names:
            (root / split / "images" / f"{n}.jpg").write_bytes(b"fake")
            (root / split / "labels" / f"{n}.txt").write_text("3 0.5 0.5 0.1 0.1\n")


def test_make_splits_end_to_end(tmp_path):
    _fake_rdd(tmp_path / "rdd")
    lists = make_splits(tmp_path / "rdd", tmp_path / "out")

    assert len(lists["all_train"]) + len(lists["all_val"]) == 40
    assert len(lists["india_test"]) == 2                      # only India images from val/
    assert all(country_of(p) == "India" for p in lists["india_train"] + lists["india_val"])
    assert set(lists["india_train"]) <= set(lists["all_train"])  # India runs use the SAME split

    data = yaml.safe_load((tmp_path / "out" / "data_india.yaml").read_text())
    assert data["test"].endswith("india_test.txt") and data["names"][3] == "pothole"
