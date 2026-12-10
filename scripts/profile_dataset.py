"""Profile a dataset folder before using it: files, label format, class counts, image sizes.

Why: never guess a label format or class mapping (CLAUDE.md rule). This script tells us what is
really inside a dataset and draws its boxes on a few images so we can SEE the labels are right.

Works on any folder, on Kaggle or the laptop:
    python profile_dataset.py /kaggle/input/some-dataset --name rdd2022 --out /kaggle/working/profile/rdd2022

Output: a printed report (also saved as report.txt) + a few images with boxes drawn, in --out.
"""
from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterator, TypeVar

import cv2
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
SPLIT_NAMES = {"train", "val", "valid", "validation", "test"}
SEED = 42  # fixed so the same sample images are picked every run
READ_THREADS = 32  # Kaggle's dataset disk is a network drive: slow per file, fast in parallel

_report: list[str] = []
T = TypeVar("T")
R = TypeVar("R")


def log(text: str = "") -> None:
    """Print and remember the line, so the whole report can be saved to report.txt at the end."""
    print(text, flush=True)  # flush: show output live in the notebook, not all at the end
    _report.append(text)


def read_many(func: Callable[[T], R], items: list[T], what: str) -> Iterator[R]:
    """Apply func to every item using many threads, printing progress every 5000 items.

    Reading 47K tiny files one by one over a network disk takes ~30 min; in parallel, ~1-2 min.
    Results come back in the same order as items.
    """
    with ThreadPoolExecutor(READ_THREADS) as pool:
        for i, result in enumerate(pool.map(func, items), 1):
            if i % 5000 == 0 or i == len(items):
                print(f"  ...read {i}/{len(items)} {what}", flush=True)  # progress only, not in report
            yield result


# ---------- label parsing (small pure functions, unit-tested) ----------

def parse_yolo_line(line: str) -> tuple[int, float, float, float, float] | None:
    """Parse a YOLO box line 'class cx cy w h' (coords normalised 0-1). None if not that format."""
    parts = line.split()
    if len(parts) != 5:
        return None  # 0 values = blank; >5 values usually means a segmentation polygon
    try:
        return int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except ValueError:
        return None


def yolo_label_for(image: Path) -> Path:
    """Standard YOLO layout pairs .../images/x.jpg with .../labels/x.txt."""
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):  # replace the LAST 'images' folder in the path
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")  # fallback: label next to the image


def read_voc(xml_path: Path) -> list[tuple[str, int, int, int, int]]:
    """Read a Pascal VOC .xml file -> [(class_name, xmin, ymin, xmax, ymax)] in pixels."""
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        name = (obj.findtext("name") or "").strip()
        x1, y1, x2, y2 = (int(float(bb.findtext(k) or 0)) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((name, x1, y1, x2, y2))
    return boxes


def split_of(path: Path, root: Path) -> str:
    """Which split (train/val/test) a file belongs to, from its folder names."""
    for part in path.relative_to(root).parts[:-1]:
        if part.lower() in SPLIT_NAMES:
            return part.lower()
    return "(no split)"


# ---------- report sections ----------

def print_tree(root: Path, max_depth: int = 3, max_lines: int = 40) -> None:
    dirs = sorted([root, *(p for p in root.rglob("*") if p.is_dir())])
    for n, d in enumerate(dirs):
        if n >= max_lines:
            log("  ... (more folders)")
            break
        depth = len(d.relative_to(root).parts)
        if depth <= max_depth:
            n_files = sum(1 for f in d.iterdir() if f.is_file())
            log("  " * depth + f"{d.name}/  ({n_files} files)")


def profile_yaml(files: list[Path]) -> dict[int, str]:
    """Print data.yaml-style files. Returns class names if one defines them (id -> name)."""
    names: dict[int, str] = {}
    for f in files[:3]:
        log(f"--- {f.name} ---")
        text = f.read_text(errors="replace")
        for line in text.splitlines()[:40]:
            log("  " + line)
        try:
            data = yaml.safe_load(text) or {}
        except yaml.YAMLError:
            continue
        found = data.get("names") if isinstance(data, dict) else None
        if isinstance(found, list):
            names = dict(enumerate(found))
        elif isinstance(found, dict):
            names = {int(k): v for k, v in found.items()}
    return names


def profile_videos(videos: list[Path]) -> None:
    for v in videos[:20]:
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        secs = frames / fps if fps else 0
        log(f"  {v.name}: {w}x{h}, {fps:.1f} fps, {frames} frames ({secs:.0f} s), "
            f"{v.stat().st_size / 1e6:.1f} MB")


def profile_yolo(labels: list[Path], root: Path) -> None:
    per_split: dict[str, Counter] = defaultdict(Counter)
    values_per_line: Counter = Counter()
    empty_files = bad_coords = 0
    samples: list[str] = []
    texts = read_many(lambda p: p.read_text(errors="replace"), labels, "label files")
    for lf, text in zip(labels, texts):
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            empty_files += 1  # an image with no damage: valid "background" example
        for ln in lines:
            values_per_line[len(ln.split())] += 1
            box = parse_yolo_line(ln)
            if box is None:
                continue
            cls, cx, cy, w, h = box
            per_split[split_of(lf, root)][cls] += 1
            if not all(0 <= v <= 1 for v in (cx, cy, w, h)):
                bad_coords += 1
            if len(samples) < 5:
                samples.append(f"{lf.name}: {ln.strip()}")
    log(f"  label files: {len(labels)}, empty (no boxes): {empty_files}")
    log(f"  values per line (5 = box, more = polygon): {dict(values_per_line)}")
    log(f"  boxes with coords outside 0-1: {bad_coords}")
    total: Counter = Counter()
    for split, counts in sorted(per_split.items()):
        log(f"  [{split}] boxes per class id: {dict(sorted(counts.items()))}")
        total.update(counts)
    log(f"  [all] boxes per class id: {dict(sorted(total.items()))}")
    log("  sample lines:")
    for s in samples:
        log("    " + s)


def profile_voc(xmls: list[Path], root: Path) -> None:
    per_split: dict[str, Counter] = defaultdict(Counter)
    samples: list[str] = []

    def safe_read(x: Path) -> list[tuple[str, int, int, int, int]]:
        try:
            return read_voc(x)
        except ET.ParseError:
            return []  # not a VOC file

    for x, boxes in zip(xmls, read_many(safe_read, xmls, "xml files")):
        for name, *coords in boxes:
            per_split[split_of(x, root)][name] += 1
            if len(samples) < 5:
                samples.append(f"{x.name}: {name} {coords}")
    log(f"  xml files: {len(xmls)}")
    for split, counts in sorted(per_split.items()):
        log(f"  [{split}] boxes per class name: {dict(counts.most_common())}")
    log("  sample objects:")
    for s in samples:
        log("    " + s)


def draw_samples(images: list[Path], xml_by_stem: dict[str, Path], names: dict[int, str],
                 out: Path, n: int) -> None:
    """Draw ground-truth boxes on n random labelled images, so we can check labels by eye."""
    rng = random.Random(SEED)
    candidates = images[:]
    rng.shuffle(candidates)
    saved = 0
    for img_path in candidates:
        if saved >= n:
            break
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes: list[tuple[str, int, int, int, int]] = []
        yolo = yolo_label_for(img_path)
        if yolo.exists():
            for ln in yolo.read_text(errors="replace").splitlines():
                b = parse_yolo_line(ln)
                if b:
                    cls, cx, cy, bw, bh = b
                    # YOLO stores centre + size as fractions of the image; convert to pixel corners
                    x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                    x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                    boxes.append((f"{cls}:{names.get(cls, '?')}", x1, y1, x2, y2))
        elif img_path.stem in xml_by_stem:
            boxes = read_voc(xml_by_stem[img_path.stem])
        if not boxes:
            continue  # skip background images: nothing to check
        for label, x1, y1, x2, y2 in boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(img, label, (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imwrite(str(out / f"sample_{saved + 1}_{img_path.stem}.jpg"), img)
        saved += 1
    log(f"  saved {saved} images with boxes to {out}")


def profile(root: Path, name: str, out: Path, n_samples: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    files = [p for p in root.rglob("*") if p.is_file()]
    by_ext = Counter(p.suffix.lower() for p in files)
    images = sorted(p for p in files if p.suffix.lower() in IMAGE_EXTS)
    videos = sorted(p for p in files if p.suffix.lower() in VIDEO_EXTS)
    yamls = sorted(p for p in files if p.suffix.lower() in {".yaml", ".yml"})
    xmls = sorted(p for p in files if p.suffix.lower() == ".xml")
    jsons = sorted(p for p in files if p.suffix.lower() == ".json")
    txt_labels = sorted(p for p in files if p.suffix.lower() == ".txt" and "label" in str(p).lower())

    log(f"===== DATASET: {name} =====")
    log(f"root: {root}")
    log("\n## Folder tree")
    print_tree(root)
    log("\n## File types")
    log("  " + ", ".join(f"{ext or '(none)'}: {c}" for ext, c in by_ext.most_common()))

    names: dict[int, str] = {}
    if yamls:
        log("\n## YAML config files (class names live here)")
        names = profile_yaml(yamls)

    log(f"\n## Images: {len(images)}")
    log("  per split: " + str(dict(Counter(split_of(p, root) for p in images))))
    if images:
        # Country check: RDD2022 originally names files like India_000123.jpg
        prefixes = Counter(p.stem.split("_")[0] for p in images if "_" in p.stem)
        log(f"  filename prefixes (top 15): {dict(prefixes.most_common(15))}")
        log("  sample names: " + ", ".join(p.name for p in images[:: max(1, len(images) // 10)][:10]))
        sample = random.Random(SEED).sample(images, min(500, len(images)))
        sizes: Counter = Counter()
        for p in sample:
            img = cv2.imread(str(p))
            if img is not None:
                sizes[f"{img.shape[1]}x{img.shape[0]}"] += 1
        log(f"  image sizes (WxH, from {len(sample)} random images): {dict(sizes.most_common(10))}")

    if videos:
        log(f"\n## Videos: {len(videos)}")
        profile_videos(videos)
    if txt_labels:
        log("\n## YOLO .txt labels")
        profile_yolo(txt_labels, root)
        lbl_stems = {p.stem for p in txt_labels}
        missing = sum(1 for p in images if p.stem not in lbl_stems)
        log(f"  images with no label file: {missing}")
    if xmls:
        log("\n## XML labels (Pascal VOC?)")
        profile_voc(xmls, root)
    if jsons:
        log(f"\n## JSON files: {len(jsons)} (COCO format?)")
        for j in jsons[:3]:
            try:
                data = json.loads(j.read_text(errors="replace"))
                keys = list(data.keys()) if isinstance(data, dict) else f"list of {len(data)}"
            except (json.JSONDecodeError, UnicodeDecodeError):
                keys = "(not readable JSON)"
            log(f"  {j.name}: top-level keys = {keys}")

    if images:
        log("\n## Sample images with boxes")
        draw_samples(images, {p.stem: p for p in xmls}, names, out, n_samples)

    (out / "report.txt").write_text("\n".join(_report), encoding="utf-8")
    log(f"\nreport saved to {out / 'report.txt'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="dataset folder")
    ap.add_argument("--name", default=None, help="short name for the report")
    ap.add_argument("--out", type=Path, default=Path("profile_out"), help="where to save report + samples")
    ap.add_argument("--samples", type=int, default=5, help="how many images to draw boxes on")
    args = ap.parse_args()
    profile(args.root, args.name or args.root.name, args.out, args.samples)


if __name__ == "__main__":
    main()
