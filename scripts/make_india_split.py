"""Build the train / val / test image lists for experiments A and B (SPEC 5.2).

Why: profiling (SPEC 3.1) found that RDD2022's test/ split has NO labels, so it can't be used to measure
accuracy. Instead:
- TEST  = the labelled val/ split. The India images in it are the shared test set for Runs A and B.
- TRAIN / VAL = train/ split 90 / 10 with a fixed seed. VAL is only for picking the best epoch.
- India-only lists are subsets of the same split (country = start of the file name, e.g. India_000123.jpg).

YOLO accepts a .txt file listing image paths instead of a folder, so nothing is copied:
    python make_india_split.py /kaggle/input/.../rdd2022-yolo-crackscan-v2 --out /kaggle/working/splits
Writes: all_train.txt, all_val.txt, india_train.txt, india_val.txt, india_test.txt, all_test.txt,
        data_all.yaml (Run B) and data_india.yaml (Run A). Both use india_test.txt as `test`.
"""
from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

# Must match src/config.py CLASS_NAMES (a test checks this). Copied because Kaggle only gets this one file.
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SEED = 42
VAL_FRACTION = 0.10


def country_of(image: Path | str) -> str:
    """'India_000123.jpg' -> 'India', 'United_States_000394.jpg' -> 'United_States'.

    China has sub-sources ('China_Drone_000521') which stay separate; we only need India.
    """
    stem = Path(image).stem
    m = re.match(r"^(.*)_\d+$", stem)  # everything before the final _<number>
    return m.group(1) if m else "unknown"


def split_train_val(images: list[Path], val_fraction: float = VAL_FRACTION,
                    seed: int = SEED) -> tuple[list[Path], list[Path]]:
    """Shuffle with a fixed seed (same split every run = reproducible) and cut off val_fraction for val."""
    items = sorted(images)  # sort first so the result doesn't depend on folder listing order
    random.Random(seed).shuffle(items)
    n_val = round(len(items) * val_fraction)
    return sorted(items[n_val:]), sorted(items[:n_val])


def boxes_per_class(images: list[Path]) -> dict[int, int]:
    """Count boxes per class for a list of images (labels live in the matching labels/ folder)."""
    def read(img: Path) -> str:
        lbl = img.parent.parent / "labels" / f"{img.stem}.txt"  # .../train/images/x.jpg -> .../train/labels/x.txt
        return lbl.read_text(errors="replace") if lbl.exists() else ""

    counts: Counter = Counter()
    with ThreadPoolExecutor(32) as pool:  # network disk on Kaggle: read many files at once
        for text in pool.map(read, images):
            counts.update(int(line.split()[0]) for line in text.splitlines() if line.strip())
    return dict(sorted(counts.items()))


def write_list(path: Path, images: list[Path]) -> None:
    path.write_text("\n".join(str(p) for p in images) + "\n")


def make_splits(root: Path, out: Path, count_boxes: bool = True) -> dict[str, list[Path]]:
    out.mkdir(parents=True, exist_ok=True)
    train_dir = next(root.rglob("train/images"))
    val_dir = next(root.rglob("val/images"))
    train_imgs = [p for p in train_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    val_imgs = sorted(p for p in val_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    all_train, all_val = split_train_val(train_imgs)
    is_india = lambda p: country_of(p) == "India"  # noqa: E731 - tiny helper, clearer inline
    lists = {
        "all_train": all_train,
        "all_val": all_val,
        "all_test": val_imgs,
        "india_train": [p for p in all_train if is_india(p)],
        "india_val": [p for p in all_val if is_india(p)],
        "india_test": [p for p in val_imgs if is_india(p)],
    }
    for name, imgs in lists.items():
        write_list(out / f"{name}.txt", imgs)
        line = f"{name:12s}: {len(imgs):6d} images"
        if count_boxes:
            line += f"  boxes per class {boxes_per_class(imgs)}"
        print(line, flush=True)

    names = dict(enumerate(NAMES))
    for run, prefix in (("data_all.yaml", "all"), ("data_india.yaml", "india")):
        data = {"path": str(out), "train": str(out / f"{prefix}_train.txt"),
                "val": str(out / f"{prefix}_val.txt"), "test": str(out / "india_test.txt"), "names": names}
        (out / run).write_text(yaml.safe_dump(data, sort_keys=False))
    print("countries in train/:", dict(Counter(country_of(p) for p in train_imgs).most_common()), flush=True)
    print(f"wrote lists + data_all.yaml + data_india.yaml to {out}", flush=True)
    return lists


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="RDD2022 YOLO dataset folder")
    ap.add_argument("--out", type=Path, default=Path("splits"))
    ap.add_argument("--no-box-counts", action="store_true", help="skip reading labels (faster)")
    args = ap.parse_args()
    make_splits(args.root, args.out, count_boxes=not args.no_box_counts)


if __name__ == "__main__":
    main()
