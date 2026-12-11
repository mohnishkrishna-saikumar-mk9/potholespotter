"""Turn detections into a CSV report and a summary.

- CSV: one row per detection -> frame, class, confidence, x1, y1, x2, y2
- summary dict: count per class + health score, for the app to display
"""
from __future__ import annotations

import csv
import io
from typing import Iterable

from src.config import CLASS_NAMES
from src.detector import Detection

CSV_COLUMNS = ["frame", "class", "confidence", "x1", "y1", "x2", "y2"]


def to_rows(frames: Iterable[tuple[int, list[Detection]]]) -> list[dict]:
    """(frame number, detections) pairs -> one dict per detection. An image is just frame 0."""
    rows = []
    for frame, dets in frames:
        for d in dets:
            x1, y1, x2, y2 = d.box
            rows.append({"frame": frame, "class": d.class_name, "confidence": round(d.confidence, 4),
                         "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)})
    return rows


def to_csv(rows: list[dict]) -> str:
    """CSV text with a header row, ready for a download button."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def count_by_class(detections: Iterable[Detection]) -> dict[str, int]:
    """Count per class, always listing all 4 classes (0 if none) so tables look the same every time."""
    counts = {name: 0 for name in CLASS_NAMES.values()}
    for d in detections:
        counts[d.class_name] += 1
    return counts


def summary(detections: list[Detection], score: float) -> dict:
    """Everything the app shows next to the image."""
    from src.scoring import band

    label, colour = band(score)
    return {"counts": count_by_class(detections), "total": len(detections),
            "score": round(score, 1), "band": label, "colour": colour}
