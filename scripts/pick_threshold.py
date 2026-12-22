"""Pick the confidence threshold where F1 is highest, on the VALIDATION set only.

Why F1: a high threshold misses damage (low recall), a low one raises false alarms (low precision).
F1 = 2PR / (P + R) is only high when both are good, so its peak is a fair compromise.

Why validation only: the threshold is a setting, like the number of epochs. Choosing it on the test images
would fit it to them, and the test score would look better than the model really is. So this script always
uses the yaml's `val` images, has no option for `test`, and stops if the two overlap.

Run it once for whichever model is shipped, with the data yaml that model was trained with:
    python pick_threshold.py --weights best.pt --data data_ft.yaml --name D3 --out results/
Saves <out>/<name>_threshold.json and .md. Then copy the number into DEFAULT_CONFIDENCE (src/config.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COMPARE_WITH = (0.15, 0.35)  # shown next to the winner: the "uncertain" floor and the old untuned default


def smooth(y: np.ndarray, fraction: float = 0.1) -> np.ndarray:
    """Moving average, the same one Ultralytics uses for BoxF1_curve.png.

    The raw curve is jagged, so its highest point can be a lucky spike. Smoothing finds the middle of the hill.
    """
    width = round(len(y) * fraction * 2) // 2 + 1  # odd, so the average is centred
    padded = np.pad(y, width // 2, mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def best_threshold(confidences: np.ndarray, f1_per_class: np.ndarray) -> tuple[float, float]:
    """(confidence, mean F1) at the peak. f1_per_class has one row per class; every class counts equally."""
    f1_per_class = np.asarray(f1_per_class, dtype=float)
    if f1_per_class.size == 0 or f1_per_class.max() <= 0:
        raise ValueError("F1 is 0 everywhere: the model found nothing correct, so no threshold can be picked")
    curve = smooth(f1_per_class.mean(axis=0))
    i = int(curve.argmax())
    return float(confidences[i]), float(curve[i])


def rows_at(confidences: np.ndarray, precision: np.ndarray, recall: np.ndarray, f1: np.ndarray,
            thresholds: list[float]) -> list[dict]:
    """Mean precision / recall / F1 over the classes at each threshold (unsmoothed, as measured)."""
    rows = []
    for t in thresholds:
        i = int(np.abs(np.asarray(confidences) - t).argmin())  # nearest measured point
        rows.append({"confidence": round(float(t), 3), "precision": float(precision[:, i].mean()),
                     "recall": float(recall[:, i].mean()), "f1": float(f1[:, i].mean())})
    return rows


def image_paths(data: dict, split: str, yaml_dir: Path) -> set[Path]:
    """All image paths of one split of a YOLO data yaml (the split is a .txt list, a folder, or several)."""
    base = Path(data.get("path") or yaml_dir)
    if not base.is_absolute():
        base = yaml_dir / base
    sources = data.get(split) or []
    paths: set[Path] = set()
    for source in [sources] if isinstance(sources, str) else sources:
        p = base / source  # an absolute source replaces base
        if p.suffix == ".txt":
            paths |= {(p.parent / line.strip()).resolve() for line in p.read_text().splitlines() if line.strip()}
        elif p.is_dir():
            paths |= {f.resolve() for f in p.rglob("*") if f.is_file()}
        else:
            raise FileNotFoundError(f"{split} images not found: {p}")
    return paths


def check_val_is_not_test(data_yaml: Path) -> int:
    """Stop if any validation image is also a test image. Returns the number of validation images."""
    import yaml

    data = yaml.safe_load(data_yaml.read_text())
    val = image_paths(data, "val", data_yaml.parent)
    shared = val & image_paths(data, "test", data_yaml.parent)
    if not val:
        raise ValueError(f"{data_yaml} has no val images")
    if shared:
        raise ValueError(f"{len(shared)} validation images are also test images. Never tune on test data.")
    return len(val)


def to_markdown(rows: list[dict], best: float, title: str) -> str:
    lines = [f"### {title}", "", "| confidence | precision | recall | F1 |", "|---|---|---|---|"]
    for r in rows:
        mark = "**" if r["confidence"] == round(best, 3) else ""
        lines.append(f"| {mark}{r['confidence']:.3f}{mark} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
    return "\n".join(lines) + "\n"


def pick(weights: Path, data: Path, name: str, out_dir: Path, imgsz: int = 640,
         device: str | None = None) -> float:
    n_val = check_val_is_not_test(data)

    from ultralytics import YOLO  # imported here so the tests of the helpers above don't need it

    metrics = YOLO(str(weights)).val(data=str(data), split="val", imgsz=imgsz, device=device, plots=True,
                                     project=str((out_dir / "val_plots").resolve()), name=f"{name}_threshold",
                                     exist_ok=True)
    box = metrics.box
    best, best_f1 = best_threshold(box.px, box.f1_curve)
    rows = rows_at(box.px, box.p_curve, box.r_curve, box.f1_curve, sorted({*COMPARE_WITH, best}))
    classes = [metrics.names[int(c)] for c in box.ap_class_index]

    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"name": name, "weights": str(weights), "data": str(data), "split": "val", "val_images": n_val,
              "imgsz": imgsz, "classes_averaged": classes, "threshold": round(best, 3),
              "smoothed_f1": best_f1, "rows": rows}
    (out_dir / f"{name}_threshold.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    md = to_markdown(rows, best, f"{name}: threshold picked on {n_val} validation images")
    (out_dir / f"{name}_threshold.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Set DEFAULT_CONFIDENCE = {best:.3f} in src/config.py if this is the model you ship.")
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="the data yaml the model was trained with")
    ap.add_argument("--name", required=True, help="e.g. D3")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--imgsz", type=int, default=640, help="same image size as training")
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu")
    args = ap.parse_args()
    pick(args.weights, args.data, args.name, args.out, args.imgsz, args.device)


if __name__ == "__main__":
    main()
