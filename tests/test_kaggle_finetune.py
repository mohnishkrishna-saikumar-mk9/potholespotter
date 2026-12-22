"""Run D data logic: video ids, the leakage check, and matched sampling (no Kaggle, no model)."""
from pathlib import Path

import pytest

from scripts import kaggle_finetune
from scripts.kaggle_finetune import NAMES, drop_videos, leakage_report, sample_matched, video_id
from src.config import CLASS_NAMES


def test_names_match_config():
    assert NAMES == [CLASS_NAMES[i] for i in sorted(CLASS_NAMES)]


def test_video_id_real_bharatpothole_names():
    # Real file names from the BharatPotHole profile (docs/samples/bharatpothole/report.txt).
    assert video_id("20250525135447_0060_frame_00021_jpg.rf.a738c6a71953f3186de1565d7aa2f13c.jpg") \
        == "20250525135447_0060"
    assert video_id("signal-2025-06-26-111944_frame_00032_jpg.rf.ccd2e8f72a18154094eb9f6380d3efe0.jpg") \
        == "signal-2025-06-26-111944"
    assert video_id(Path("/tmp/bharat/test/images/20250501091922_0060_frame_00005_jpg.rf.x.jpg")) \
        == "20250501091922_0060"


def test_video_id_without_frame_is_its_own_video():
    assert video_id("India_000123.jpg") == "India_000123"


def test_leakage_report_counts_shared_videos():
    splits = {
        "train": [Path("a_frame_1.jpg"), Path("a_frame_2.jpg"), Path("b_frame_1.jpg")],
        "test": [Path("b_frame_9.jpg"), Path("c_frame_1.jpg")],
    }
    r = leakage_report(splits)
    assert r["videos_train"] == 2 and r["videos_test"] == 2
    assert r["shared_test_train"] == 1  # video "b" is in both


def test_drop_videos_removes_whole_videos():
    imgs = [Path("a_frame_1.jpg"), Path("b_frame_1.jpg"), Path("b_frame_2.jpg")]
    assert drop_videos(imgs, {"b"}) == [Path("a_frame_1.jpg")]
    assert drop_videos(imgs, set()) == imgs


def test_no_leak_after_dropping_test_videos():
    train = [Path(f"{v}_frame_{i}.jpg") for v in "abc" for i in range(3)]
    test = [Path("c_frame_7.jpg")]
    clean = drop_videos(train, {video_id(p) for p in test})
    assert leakage_report({"train": clean, "test": test})["shared_test_train"] == 0


def test_sample_matched_is_reproducible_and_sized():
    pool = [Path(f"India_{i:06d}.jpg") for i in range(100)]
    a, b = sample_matched(pool, 30, seed=42), sample_matched(list(reversed(pool)), 30, seed=42)
    assert a == b  # order of the input doesn't matter
    assert len(a) == 30 and len(set(a)) == 30 and set(a) <= set(pool)
    assert sample_matched(pool, 500) == sorted(pool)  # asking for more than exists -> all of them


def test_split_by_video_keeps_each_video_in_one_split():
    from scripts.kaggle_finetune import split_by_video
    imgs = [Path(f"v{v:02d}_frame_{i:05d}_jpg.rf.x.jpg") for v in range(40) for i in range(5)]
    out = split_by_video(imgs, seed=42)
    assert sum(len(v) for v in out.values()) == len(imgs)  # every frame used once
    r = leakage_report(out)
    assert r["shared_test_train"] == r["shared_test_valid"] == r["shared_train_valid"] == 0
    assert (r["videos_train"], r["videos_valid"], r["videos_test"]) == (28, 6, 6)  # 70 / 15 / 15 of 40 videos
    assert split_by_video(list(reversed(imgs)), seed=42) == out  # input order doesn't matter


def test_rdd_copy_is_shrunk_to_imgsz(tmp_path, monkeypatch):
    # At imgsz 960 a copy shrunk to 640 px would throw away the detail Run E is meant to test.
    calls = []

    class Stop(Exception):
        pass

    def fake_sh(*args):
        calls.append(args)
        raise Stop  # the resize is the first command; nothing after it matters here

    monkeypatch.setattr(kaggle_finetune, "TMP", tmp_path)
    monkeypatch.setattr(kaggle_finetune, "find_dir", lambda name: Path(name))
    monkeypatch.setattr(kaggle_finetune, "sh", fake_sh)
    with pytest.raises(Stop):
        kaggle_finetune.prepare_data({"imgsz": 960}, tmp_path, tmp_path)
    args = calls[0]
    assert args[args.index("--max-side") + 1] == "960"
    assert args[args.index("--out") + 1] == str(tmp_path / "rdd960")
