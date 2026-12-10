"""Convert BharatPotHole labels to our class IDs, so it can be used for Run C (SPEC 5.2).

Why: profiling (SPEC 3.1) found two problems:
1. Its only class `pothole` has ID 0, but in our project 0 = longitudinal crack, and pothole = 3.
2. ~370 label lines are polygons (class x1 y1 x2 y2 ...), not boxes (class cx cy w h).
   We turn each polygon into the smallest box that contains all its points.

Kaggle datasets are read-only, so we write a converted copy:
    python convert_bharatpothole.py <bharatpothole_root> --out /kaggle/working/bharatpothole_yolo
Output: <out>/{train,valid,test}/{images,labels}/ + <out>/data.yaml (with all 4 of our class names).
"""
from __future__ import annotations

import argparse
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

SOURCE_POTHOLE_ID = 0  # BharatPotHole data.yaml: names: ['pothole']
TARGET_POTHOLE_ID = 3  # our SPEC Section 2
OUR_NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
SPLITS = ["train", "valid", "test"]


def clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


def convert_line(line: str) -> str | None:
    """Convert one BharatPotHole label line to a YOLO box line with our pothole ID.

    Box     '0 cx cy w h'              -> '3 cx cy w h'
    Polygon '0 x1 y1 x2 y2 x3 y3 ...'  -> '3 cx cy w h' of the box around all points
    Returns None for anything else (blank, wrong class, broken line) so the caller can count it.
    """
    parts = line.split()
    if not parts:
        return None
    try:
        cls = int(parts[0])
        vals = [float(p) for p in parts[1:]]
    except ValueError:
        return None
    if cls != SOURCE_POTHOLE_ID:
        return None  # unexpected class: never guess what it means

    if len(vals) == 4:  # already a box
        cx, cy, w, h = vals
    elif len(vals) >= 6 and len(vals) % 2 == 0:  # polygon: at least 3 (x, y) points
        xs, ys = vals[0::2], vals[1::2]
        x1, x2 = clip01(min(xs)), clip01(max(xs))
        y1, y2 = clip01(min(ys)), clip01(max(ys))
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    else:
        return None
    if w <= 0 or h <= 0:
        return None  # zero-size box teaches the model nothing
    return f"{TARGET_POTHOLE_ID} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def convert_label_text(text: str) -> tuple[list[str], Counter]:
    """Convert all lines of one label file. Returns (new lines, counts of what happened)."""
    stats: Counter = Counter()
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        new = convert_line(line)
        if new is None:
            stats["skipped"] += 1
        else:
            stats["polygon" if len(line.split()) > 5 else "box"] += 1
            out.append(new)
    return out, stats


def find_split_dirs(root: Path) -> dict[str, Path]:
    """Find train/valid/test folders that contain images/ and labels/ (the Kaggle copy is nested)."""
    found = {}
    for split in SPLITS:
        hits = [p for p in root.rglob(split) if (p / "images").is_dir() and (p / "labels").is_dir()]
        if hits:
            found[split] = hits[0]
    return found


def convert_dataset(root: Path, out: Path) -> Counter:
    total: Counter = Counter()
    splits = find_split_dirs(root)
    if not splits:
        raise SystemExit(f"No train/valid/test folders with images/ + labels/ under {root}")

    for split, src in splits.items():
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        images = sorted(p for p in (src / "images").iterdir() if p.is_file())

        def handle(img: Path) -> Counter:
            # Copy the image as-is; write a converted label next to it (same stem, .txt).
            shutil.copy2(img, out / split / "images" / img.name)
            lbl = src / "labels" / f"{img.stem}.txt"
            text = lbl.read_text(errors="replace") if lbl.exists() else ""
            lines, stats = convert_label_text(text)
            (out / split / "labels" / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            stats["images"] += 1
            return stats

        with ThreadPoolExecutor(32) as pool:  # Kaggle input disk is slow per file, fast in parallel
            split_stats = sum(pool.map(handle, images), Counter())
        print(f"{split}: {dict(split_stats)}", flush=True)
        total += split_stats

    data = {"path": str(out), "names": dict(enumerate(OUR_NAMES))}
    data.update({("val" if s == "valid" else s): f"{s}/images" for s in splits})
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"total: {dict(total)}\nwrote {out / 'data.yaml'}", flush=True)
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="BharatPotHole dataset folder")
    ap.add_argument("--out", type=Path, default=Path("bharatpothole_yolo"))
    args = ap.parse_args()
    convert_dataset(args.root, args.out)


if __name__ == "__main__":
    main()
