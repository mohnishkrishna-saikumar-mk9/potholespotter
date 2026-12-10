"""Copy a YOLO dataset to a fast local disk, shrinking every image to at most 640 px on its longest side.

Why: on Kaggle the datasets sit on a slow network disk, and RDD2022 has huge Norway photos (4040x2035).
YOLO shrinks every image to 640 anyway, but it would re-read and re-shrink them EVERY epoch, so the GPU
would sit waiting for the CPU. Doing it once up front makes each epoch much faster.

Labels are copied unchanged: YOLO coordinates are fractions of width/height, and we keep the aspect ratio,
so a box at "50% across" is still at 50% across after resizing.

    python resize_copy.py /kaggle/input/.../rdd2022-yolo-crackscan-v2 --out /tmp/rdd640 --splits train val
"""
from __future__ import annotations

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MAX_SIDE = 640


def resized_size(w: int, h: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """New (w, h) with the longest side <= max_side, aspect ratio kept. Never makes images bigger."""
    scale = max_side / max(w, h)
    if scale >= 1:
        return w, h
    return max(1, round(w * scale)), max(1, round(h * scale))


def copy_one(args: tuple[Path, Path, Path, int]) -> str:
    """Resize one image and copy its label. Returns 'resized', 'copied' or 'unreadable'."""
    img_path, out_img_dir, out_lbl_dir, max_side = args
    label = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    if label.exists():
        shutil.copyfile(label, out_lbl_dir / label.name)
    img = cv2.imread(str(img_path))
    if img is None:
        return "unreadable"
    h, w = img.shape[:2]
    new_w, new_h = resized_size(w, h, max_side)
    if (new_w, new_h) == (w, h):
        shutil.copyfile(img_path, out_img_dir / img_path.name)  # already small: copy bytes, no quality loss
        return "copied"
    small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)  # INTER_AREA: best for shrinking
    cv2.imwrite(str(out_img_dir / img_path.name), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return "resized"


def resize_copy(root: Path, out: Path, splits: list[str], max_side: int = MAX_SIDE) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in splits:
        src = next(root.rglob(f"{split}/images"))
        out_img, out_lbl = out / split / "images", out / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        jobs = [(p, out_img, out_lbl, max_side) for p in sorted(src.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        # Decoding big JPEGs is CPU work, so use processes (one per core), not threads.
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            for i, status in enumerate(pool.map(copy_one, jobs, chunksize=64), 1):
                counts[status] = counts.get(status, 0) + 1
                if i % 5000 == 0 or i == len(jobs):
                    print(f"  {split}: {i}/{len(jobs)} done", flush=True)
    print(f"resize_copy -> {out}: {counts}", flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--max-side", type=int, default=MAX_SIDE)
    args = ap.parse_args()
    resize_copy(args.root, args.out, args.splits, args.max_side)


if __name__ == "__main__":
    main()
