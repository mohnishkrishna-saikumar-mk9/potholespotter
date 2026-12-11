"""Road health score (0-100) from detections. See SPEC 6.1.

- damage = sum over detections of weight[class] * (box area / image area)
- score  = max(0, 100 - DAMAGE_SCALE * damage)
- bands:   80-100 Good, 50-79 Fair, 0-49 Poor
- video:   average score over the processed frames
"""
from __future__ import annotations

from typing import Iterable, Sequence

from src.config import DAMAGE_SCALE, DAMAGE_WEIGHTS, SCORE_BANDS
from src.detector import Detection


def damage(detections: Iterable[Detection], image_w: int, image_h: int) -> float:
    """Weighted fraction of the image covered by damage. Bigger and worse damage -> bigger number."""
    image_area = float(image_w * image_h)
    if image_area <= 0:
        raise ValueError("image size must be positive")
    total = 0.0
    for d in detections:
        x1, y1, x2, y2 = d.box
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        total += DAMAGE_WEIGHTS[d.class_id] * box_area / image_area
    return total


def health_score(detections: Iterable[Detection], image_w: int, image_h: int) -> float:
    """100 = no visible damage. Clamped at 0 so a very bad road never goes negative."""
    return max(0.0, 100.0 - DAMAGE_SCALE * damage(detections, image_w, image_h))


def video_score(frame_scores: Sequence[float]) -> float:
    """Average of the per-frame scores. No frames processed -> nothing seen -> 100."""
    return sum(frame_scores) / len(frame_scores) if frame_scores else 100.0


def band(score: float) -> tuple[str, str]:
    """(label, colour) for a score, e.g. (\"Fair\", \"orange\")."""
    for low, label, colour in SCORE_BANDS:
        if score >= low:
            return label, colour
    return SCORE_BANDS[-1][1], SCORE_BANDS[-1][2]
