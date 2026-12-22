"""Phase 8 on Kaggle: fine-tune Run B on BharatPotHole + Indian RDD2022 images (Runs D, E, F).

Why fine-tune: Run C showed Run B scores almost 0 on BharatPotHole (domain shift: other camera, angle, roads).
Showing the model some of that kind of data should fix it. Mixing in the same number of RDD2022 India images
stops it from forgetting cracks ("catastrophic forgetting"); we check that by testing on BOTH test sets.

Data-leakage guard: BharatPotHole images are frames cut from videos ("<video>_frame_00021_jpg.rf.<hash>").
If frames of one video are in train AND test, the test only measures memory. We count shared videos and drop
any test video's frames from train/valid. The test split itself is never changed, so the score stays comparable
with Run C (Run B on the same test: mAP50 0.0248).

Run D found 89 of the 93 official test videos also in train, leaving only 395 clean frames. So config
"bharat_split": "by_video" (Run D2) instead pools ALL frames and splits by VIDEO (70/15/15, seed 42): every
frame is used and no video is in two splits. That makes a new test set, so Run B is measured on it too
("eval_run_b"), giving a fair before/after on the same images.

Run D2 kept India well but forgot other countries (all-country mAP50 0.571 -> 0.467), because every replay
image was Indian. Config "replay_from": "all" (Run D3) samples the replay images from ALL countries' training
images instead, and "eval_all_test" adds the all-country test to the same run.

Run E goes back to D2's data and trains at "imgsz": 960. The local RDD2022 copy is shrunk to the same size as
imgsz, so the larger photos really keep more detail (a copy shrunk to 640 px would only be blown up again).

Run F1 adds wet and water-filled potholes ("wet_potholes": true) to the training images only, so validation and
all tests stay the same as in D2. The dataset also contains RDD2022 images, which are left out: some could be in
our test set. MWPD pictures that look like a test image are left out too (see profile_mwpd.py).

Needs as Kaggle inputs: RDD2022 YOLO, BharatPotHole, and the Run B notebook output (for B's best.pt).
    python -u kaggle_finetune.py config.json
"""
from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
TMP = Path("/tmp")
BHARAT_LOCAL = Path("/tmp/bharat")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]


# ---------- pure helpers (unit-tested, no Kaggle needed) ----------

def video_id(image: Path | str) -> str:
    """Which source video a BharatPotHole frame came from.

    '20250525135447_0060_frame_00021_jpg.rf.a738c6.jpg' -> '20250525135447_0060'
    'signal-2025-06-26-111944_frame_00032_jpg.rf.ccd2.jpg' -> 'signal-2025-06-26-111944'
    Anything without '_frame_' is treated as its own video (no false grouping).
    """
    name = Path(image).name
    m = re.match(r"^(.*?)_frame_\d+", name)
    return m.group(1) if m else Path(image).stem


def leakage_report(splits: dict[str, list[Path]]) -> dict[str, int]:
    """How many videos each pair of splits shares (0 everywhere = no leakage)."""
    vids = {k: {video_id(p) for p in v} for k, v in splits.items()}
    keys = sorted(vids)
    report = {f"videos_{k}": len(vids[k]) for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            report[f"shared_{a}_{b}"] = len(vids[a] & vids[b])
    return report


def drop_videos(images: list[Path], banned: set[str]) -> list[Path]:
    """Keep only frames whose video is not banned (used to keep test videos out of train/valid)."""
    return [p for p in images if video_id(p) not in banned]


def sample_matched(pool: list[Path], n: int, seed: int = 42) -> list[Path]:
    """n images from pool, the same ones every run (sorted first, fixed seed). All of them if pool is smaller."""
    items = sorted(pool)
    if n >= len(items):
        return items
    return sorted(random.Random(seed).sample(items, n))


def split_by_video(images: list[Path], fractions: tuple[float, float] = (0.70, 0.15),
                   seed: int = 42) -> dict[str, list[Path]]:
    """Split frames so each VIDEO lands in exactly one of train / valid / test.

    Videos (not frames) are shuffled with a fixed seed and cut by the fractions for train and valid;
    the rest is test. Sorted first, so the result does not depend on folder listing order.
    """
    videos = sorted({video_id(p) for p in images})
    random.Random(seed).shuffle(videos)
    n_train = round(len(videos) * fractions[0])
    n_valid = round(len(videos) * fractions[1])
    where = {v: "train" for v in videos[:n_train]}
    where.update({v: "valid" for v in videos[n_train:n_train + n_valid]})
    where.update({v: "test" for v in videos[n_train + n_valid:]})
    out: dict[str, list[Path]] = {"train": [], "valid": [], "test": []}
    for p in sorted(images):
        out[where[video_id(p)]].append(p)
    return out


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


# ---------- Kaggle steps ----------

def sh(*args: str) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def find_dir(name: str) -> Path:
    for depth in range(1, 6):
        hits = [p for p in INPUT.glob("/".join(["*"] * depth)) if p.is_dir() and p.name == name]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not attached: Add Input -> search for it")


def find_run_b_weights() -> Path:
    hits = sorted(p for p in INPUT.rglob("best.pt") if "B_all" in str(p))
    if not hits:
        raise FileNotFoundError("Run B best.pt not found: Add Input -> Your Work -> the Run B training notebook")
    return hits[0]


def write_list(path: Path, images: list[Path]) -> Path:
    path.write_text("\n".join(str(p) for p in images) + "\n")
    return path


def prepare_wet_potholes(rdd_local: Path) -> list[Path]:
    """Copy the usable MWPD images and labels to local disk (YOLO wants .../images/x.jpg + .../labels/x.txt)."""
    from profile_mwpd import label_of, new_mwpd_images

    out = TMP / "mwpd"
    for sub in ("images", "labels"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    copied = []
    for image in new_mwpd_images(find_dir("mwpd-rdd-india-japan-dataset"), [rdd_local / "val" / "images", BHARAT_LOCAL]):
        copied.append(Path(shutil.copyfile(image, out / "images" / image.name)))
        shutil.copyfile(label_of(image), out / "labels" / f"{image.stem}.txt")
    return copied


def prepare_data(cfg: dict, splits_dir: Path, results: Path) -> tuple[Path, Path, Path]:
    """Build the mixed train/val lists. Returns yamls whose `test` is: Bharat test, India test, all-country test."""
    import yaml

    # RDD2022: shrink once to local disk, then the same India lists as Runs A/B (same seed -> same split).
    # Shrink to imgsz, not always 640: at imgsz 960 a 640 px copy would have lost the detail we want to test.
    rdd_local = TMP / f"rdd{cfg['imgsz']}"
    if not (rdd_local / "val" / "images").exists():
        sh(sys.executable, "-u", "resize_copy.py", str(find_dir("rdd2022-yolo-crackscan-v2")),
           "--out", str(rdd_local), "--splits", "train", "val", "--max-side", str(cfg["imgsz"]))
    sh(sys.executable, "-u", "make_india_split.py", str(rdd_local), "--out", str(splits_dir), "--no-box-counts")
    read = lambda name: [Path(l) for l in (splits_dir / f"{name}.txt").read_text().split()]  # noqa: E731
    india_train, india_val = read("india_train"), read("india_val")
    # Replay pool: the RDD2022 images mixed in so the model is reminded of what it already knew.
    # "india" (Runs D, D2) or "all" countries (Run D3, against forgetting outside India).
    replay_pool = read("all_train") if cfg.get("replay_from", "india") == "all" else india_train

    # BharatPotHole: our class IDs (pothole = 3), polygons -> boxes.
    if not (BHARAT_LOCAL / "data.yaml").exists():
        sh(sys.executable, "-u", "convert_bharatpothole.py", str(find_dir("bharatpothole")), "--out", str(BHARAT_LOCAL))
    b = {s: list_images(BHARAT_LOCAL / s / "images") for s in ("train", "valid", "test")}

    before = leakage_report(b)
    if cfg.get("bharat_split", "official") == "by_video":
        # Run D2: pool every frame and split by video, so nothing is thrown away and nothing leaks.
        new = split_by_video(b["train"] + b["valid"] + b["test"], seed=cfg["seed"])
        b_train, b_val, b_test = new["train"], new["valid"], new["test"]
        leak = {"split": "by_video", "before": before,
                "after": leakage_report({"train": b_train, "valid": b_val, "test": b_test})}
    else:
        # Run D: keep the official test, drop its videos from train/valid.
        b_test = b["test"]
        test_videos = {video_id(p) for p in b_test}
        b_train, b_val = drop_videos(b["train"], test_videos), drop_videos(b["valid"], test_videos)
        leak = {"split": "official", "before": before,
                "after": leakage_report({"train": b_train, "valid": b_val, "test": b_test}),
                "dropped_train_frames": len(b["train"]) - len(b_train),
                "dropped_valid_frames": len(b["valid"]) - len(b_val)}
    print("LEAKAGE", json.dumps(leak), flush=True)
    (results / "leakage.json").write_text(json.dumps(leak, indent=2))

    n_india = round(len(b_train) * cfg["india_ratio"])
    train = b_train + sample_matched(replay_pool, n_india, cfg["seed"])
    wet = prepare_wet_potholes(rdd_local) if cfg.get("wet_potholes") else []
    train += wet
    # india_val_ratio: None = all 641 India val images (Run D); a number = that many per Bharat val frame, so
    # the "best epoch" is judged on both datasets, not mostly on India (Run D finding 4).
    ratio = cfg.get("india_val_ratio")
    india_val_used = india_val if ratio is None else sample_matched(india_val, round(len(b_val) * ratio), cfg["seed"])
    val = b_val + india_val_used
    counts = {"bharat_train": len(b_train), "replay_from": cfg.get("replay_from", "india"),
              "replay_train": len(train) - len(b_train) - len(wet), "wet_train": len(wet),
              "bharat_val": len(b_val), "india_val": len(india_val_used), "bharat_test": len(b_test)}
    print("DATA", json.dumps(counts), flush=True)
    (results / "data_counts.json").write_text(json.dumps(counts, indent=2))

    names = dict(enumerate(NAMES))
    base = {"path": str(splits_dir), "train": str(write_list(splits_dir / "ft_train.txt", train)),
            "val": str(write_list(splits_dir / "ft_val.txt", val)), "names": names}
    data_yaml = splits_dir / "data_ft.yaml"
    data_yaml.write_text(yaml.safe_dump({**base, "test": str(write_list(splits_dir / "bharat_test.txt", b_test))},
                                        sort_keys=False))
    india_yaml = splits_dir / "data_ft_india.yaml"
    india_yaml.write_text(yaml.safe_dump({**base, "test": str(splits_dir / "india_test.txt")}, sort_keys=False))
    all_yaml = splits_dir / "data_ft_alltest.yaml"
    all_yaml.write_text(yaml.safe_dump({**base, "test": str(splits_dir / "all_test.txt")}, sort_keys=False))
    return data_yaml, india_yaml, all_yaml


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text())
    run = cfg["run_name"]
    print("CONFIG", json.dumps(cfg), flush=True)

    import torch
    assert torch.cuda.is_available(), "No GPU! Settings -> Accelerator -> GPU"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    results = WORK / "results"
    results.mkdir(parents=True, exist_ok=True)
    data_yaml, india_yaml, all_yaml = prepare_data(cfg, WORK / "splits", results)

    # Start from Run B. optimizer is set explicitly: with "auto", Ultralytics ignores lr0 on short trainings.
    from ultralytics import YOLO
    weights_b = find_run_b_weights()
    print("start from:", weights_b, flush=True)
    model = YOLO(str(weights_b))
    model.train(data=str(data_yaml), epochs=cfg["epochs"], patience=cfg["patience"], imgsz=cfg["imgsz"],
                batch=cfg["batch"], optimizer=cfg["optimizer"], lr0=cfg["lr0"], seed=cfg["seed"],
                deterministic=True, workers=cfg["workers"], device=cfg["device"], project=str(WORK / "runs"),
                name=run, exist_ok=True, plots=True, **cfg.get("train_extra", {}))
    run_dir = WORK / "runs" / run
    best = run_dir / "weights" / "best.pt"

    # Test once, after training: the new domain AND the old one (did it forget?).
    tests = [(f"{run}_bharat_test", data_yaml, best), (f"{run}_india_test", india_yaml, best)]
    if cfg.get("eval_all_test"):  # did it forget the other countries? (Run B: 0.571)
        tests.append((f"{run}_all_test", all_yaml, best))
    if cfg.get("eval_run_b"):  # new test split -> measure the starting model on it too (fair before/after)
        tests.append((f"B_all_yolo26n_{run}_bharat_test", data_yaml, weights_b))
    for name, yml, w in tests:
        sh(sys.executable, "-u", "evaluate.py", "--weights", str(w), "--data", str(yml), "--split", "test",
           "--name", name, "--out", str(results), "--imgsz", str(cfg["imgsz"]), "--device", "0")

    # Best confidence threshold, picked on the validation images. check=False: a problem here must not cost us
    # the trained model, which is only exported below.
    subprocess.run([sys.executable, "-u", "pick_threshold.py", "--weights", str(best), "--data", str(data_yaml),
                    "--name", run, "--out", str(results), "--imgsz", str(cfg["imgsz"]), "--device", "0"], check=False)

    export = WORK / "export" / run
    if export.exists():
        shutil.rmtree(export)
    export.mkdir(parents=True)
    (export / "config.json").write_text(json.dumps(cfg, indent=2))
    shutil.copy(best, export / "best.pt")
    for f in run_dir.iterdir():
        if f.is_file():
            shutil.copy(f, export / f.name)
    shutil.copytree(results, export / "metrics", ignore=shutil.ignore_patterns("val_plots"))
    shutil.make_archive(str(WORK / f"export_{run}"), "zip", export)
    print("DONE ->", WORK / f"export_{run}.zip", flush=True)


if __name__ == "__main__":
    main()
