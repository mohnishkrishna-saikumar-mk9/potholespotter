"""Measure a trained model on a test set: precision, recall, mAP@0.5 and mAP@0.5:0.95, per class and overall.

Why per class: potholes are only 12% of the boxes (SPEC 3.1). One overall number can look fine while the
pothole score is poor, so we always show every class.

    python evaluate.py --weights best.pt --data data_all.yaml --split test --name B_india_test --out results/
Saves <out>/<name>.csv and <out>/<name>.md (a table you can paste into results/experiments.md).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

COLUMNS = ["class", "images", "instances", "precision", "recall", "mAP50", "mAP50-95"]


def build_rows(summary: list[dict], results: dict[str, float]) -> list[dict]:
    """Turn Ultralytics' metrics.summary() + metrics.results_dict into our table rows (classes + 'all').

    Kept separate from the model so it can be unit-tested with plain dicts.
    """
    rows = []
    for s in summary:
        rows.append({
            "class": s["Class"],
            "images": s["Images"],
            "instances": s["Instances"],
            "precision": s.get("Box-P", s.get("P")),
            "recall": s.get("Box-R", s.get("R")),
            "mAP50": s["mAP50"],
            "mAP50-95": s["mAP50-95"],
        })
    rows.append({
        "class": "all",
        "images": "",
        "instances": sum(r["instances"] for r in rows),
        "precision": results["metrics/precision(B)"],
        "recall": results["metrics/recall(B)"],
        "mAP50": results["metrics/mAP50(B)"],
        "mAP50-95": results["metrics/mAP50-95(B)"],
    })
    return rows


def to_markdown(rows: list[dict], title: str) -> str:
    """Markdown table; metrics shown with 3 decimals exactly as measured (never rounded up by hand)."""
    lines = [f"### {title}", "", "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in rows:
        cells = [f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save(rows: list[dict], out_dir: Path, name: str, title: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    md = to_markdown(rows, title)
    (out_dir / f"{name}.md").write_text(md, encoding="utf-8")
    return md


def evaluate(weights: Path, data: Path, split: str, name: str, out_dir: Path,
             imgsz: int = 640, device: str | None = None) -> list[dict]:
    from ultralytics import YOLO  # imported here so tests of the helpers above don't need it

    model = YOLO(str(weights))
    metrics = model.val(data=str(data), split=split, imgsz=imgsz, device=device, plots=True,
                        project=str(out_dir / "val_plots"), name=name, exist_ok=True)
    rows = build_rows(metrics.summary(), metrics.results_dict)
    speed = metrics.speed  # ms per image: preprocess / inference / postprocess, on THIS device
    title = (f"{name} — split `{split}` of `{Path(data).name}`, weights `{Path(weights).name}`, imgsz {imgsz}, "
             f"inference {speed['inference']:.1f} ms/img on {device or 'auto'}")
    print(save(rows, out_dir, name, title))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test", help="train / val / test key in the data yaml")
    ap.add_argument("--name", required=True, help="e.g. B_india_test")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu")
    args = ap.parse_args()
    evaluate(args.weights, args.data, args.split, args.name, args.out, args.imgsz, args.device)


if __name__ == "__main__":
    main()
