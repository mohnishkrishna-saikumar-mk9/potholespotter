"""Profile the wet-pothole dataset (MWPD + RDD India/Japan) before using it in Run F.

Two questions decide what we may use:
1. Which images are really new? The dataset also contains RDD2022 India and Japan images, which we already have.
   Its author made a new train/val split, so its "train" can hold images from OUR test set. That would be leakage.
2. Do any of the other (MWPD) images look the same as an image in our RDD2022 or BharatPotHole tests?
   File names can't answer that, so we compare the pictures themselves with a perceptual hash.

    python profile_mwpd.py <mwpd_root> --rdd <rdd_root> --bharat <bharat_root> --out profile/mwpd
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
# RDD2022 photos were renamed with the country twice: 'India_India_000123.jpg' is our 'India_000123.jpg'.
RDD_NAME = re.compile(r"^(?:India|Japan)_((?:India|Japan)_\d+)$")
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
MAX_DISTANCE = 20  # of 256 bits: re-saved or resized copies differ by a few bits, different photos by ~100


def rdd_stem(image: Path | str) -> str | None:
    """The RDD2022 name behind a file name, or None if it does not come from RDD2022 (= a MWPD image)."""
    m = RDD_NAME.match(Path(image).stem)
    return m.group(1) if m else None


def name_pattern(image: Path | str) -> str:
    """'pothole_0123.jpg' -> 'pothole_#': shows which naming styles (= sources) a folder mixes."""
    return re.sub(r"\d+", "#", re.sub(r"\.rf\.[0-9a-f]+", ".rf.*", Path(image).stem))[:40]


def picture_hash(img: np.ndarray) -> np.ndarray:
    """256 bits: is each cell of a tiny grey copy brighter than its right neighbour? Survives resizing."""
    grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1])


def nearest(queries: np.ndarray, pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each query hash: (number of differing bits, index) of the closest hash in pool."""
    dist, index = [], []
    for q in queries:
        d = np.unpackbits(pool ^ q, axis=1).sum(axis=1)
        index.append(int(d.argmin()))
        dist.append(int(d.min()))
    return np.array(dist), np.array(index)


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def hash_all(images: list[Path], what: str) -> tuple[list[Path], np.ndarray]:
    def one(p: Path) -> np.ndarray | None:
        img = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        return None if img is None else picture_hash(img)

    with ThreadPoolExecutor(16) as pool:
        hashes = list(pool.map(one, images))
    ok = [(p, h) for p, h in zip(images, hashes) if h is not None]
    print(f"hashed {len(ok)}/{len(images)} {what}", flush=True)
    return [p for p, _ in ok], np.array([h for _, h in ok], dtype=np.uint8).reshape(-1, 32)


def new_mwpd_images(root: Path, test_folders: list[Path]) -> list[Path]:
    """The MWPD images that are safe to train on: not from RDD2022, and not the same picture as any test image."""
    images, hashes = hash_all([p for p in images_in(root) if not rdd_stem(p)], "MWPD images")
    keep = np.ones(len(images), dtype=bool)
    for folder in test_folders:
        others, other_hash = hash_all(images_in(folder), f"images in {folder}")
        keep &= nearest(hashes, other_hash)[0] > MAX_DISTANCE
    print(f"MWPD images kept: {keep.sum()} of {len(images)}", flush=True)
    return [p for p, k in zip(images, keep) if k]


def label_of(image: Path) -> Path:
    """.../images/train/x.jpg -> .../labels/train/x.txt"""
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    return Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")


def boxes_of(image: Path) -> list[list[float]]:
    label = label_of(image)
    text = label.read_text(errors="replace") if label.exists() else ""
    return [[float(v) for v in line.split()] for line in text.splitlines() if line.strip()]


def contact_sheet(images: list[Path], out: Path, cell: int = 320, columns: int = 5) -> None:
    """One picture with many labelled images, to check the boxes by eye."""
    tiles = []
    for p in images:
        img = cv2.resize(cv2.imread(str(p)), (cell, cell))
        for row in boxes_of(p):
            if len(row) == 5:
                c, cx, cy, w, h = row
                a = (int((cx - w / 2) * cell), int((cy - h / 2) * cell))
                b = (int((cx + w / 2) * cell), int((cy + h / 2) * cell))
                cv2.rectangle(img, a, b, (0, 0, 255), 2)
                cv2.putText(img, str(int(c)), (a[0], max(12, a[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        tiles.append(img)
    while len(tiles) % columns:
        tiles.append(np.zeros((cell, cell, 3), np.uint8))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--rdd", type=Path, required=True)
    ap.add_argument("--bharat", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images = images_in(args.root)
    rdd_named = [p for p in images if rdd_stem(p)]
    new = [p for p in images if not rdd_stem(p)]
    our_test = {p.stem for p in images_in(next(args.rdd.rglob("val/images")))}
    print(f"IMAGES total {len(images)}, named like RDD2022 {len(rdd_named)}, other (MWPD) {len(new)}")
    print("LEAK by name: images of our RDD2022 test set found here:",
          dict(Counter(p.parent.name for p in rdd_named if rdd_stem(p) in our_test)))
    print("PATTERNS", Counter((p.parent.name, name_pattern(p)) for p in new).most_common(25))

    with ThreadPoolExecutor(32) as pool:
        all_boxes = list(pool.map(boxes_of, new))
    print("LABELS values per line", dict(Counter(len(r) for b in all_boxes for r in b)),
          "| images without boxes", sum(not b for b in all_boxes),
          "| no label file", sum(not label_of(p).exists() for p in new))
    print("BOXES per class id", dict(sorted(Counter(int(r[0]) for b in all_boxes for r in b).items())), NAMES)
    widths = [r[3] for b in all_boxes for r in b if len(r) == 5]
    if widths:
        print("BOX width (fraction of image) 10/50/90%:", np.percentile(widths, [10, 50, 90]).round(3).tolist())
    step = max(1, len(new) // 300)
    shapes = [img.shape[:2] for p in new[::step] if (img := cv2.imread(str(p))) is not None]
    print("SIZES (h, w)", Counter(shapes).most_common(8), flush=True)

    # Compare pictures: MWPD vs our two test sources (BharatPotHole is re-split by us, so all of it counts).
    new, new_hash = hash_all(new, "MWPD images")
    for what, folder in (("RDD2022 test", next(args.rdd.rglob("val/images"))), ("BharatPotHole", args.bharat)):
        others, other_hash = hash_all(images_in(folder), what)
        dist, idx = nearest(new_hash, other_hash)
        hits = [(new[i].name, others[idx[i]].name, int(dist[i])) for i in np.flatnonzero(dist <= MAX_DISTANCE)]
        print(f"SAME PICTURE as {what}: {len(hits)} (distance 1/50%: {np.percentile(dist, [1, 50])})", hits[:8], flush=True)
    copies = 0
    for i in range(1, len(new_hash)):
        copies += int(np.unpackbits(new_hash[:i] ^ new_hash[i], axis=1).sum(axis=1).min() <= MAX_DISTANCE)
    print(f"NEAR COPIES inside MWPD: {copies} of {len(new)}")

    with_boxes = [p for p in new if boxes_of(p)]
    for k in range(3):
        contact_sheet(with_boxes[k * 7::max(1, len(with_boxes) // 20)][:20], args.out / f"sheet_{k + 1}.jpg")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
