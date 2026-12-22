"""Road health score (0-100) from detections. See SPEC 6.1.

- damage = sum over detections of weight[class] * (box area / image area)
- score  = max(0, 100 - DAMAGE_SCALE * damage)
- bands:   80-100 Good, 50-79 Fair, 0-49 Poor
- video:   average score over the processed frames
- warning: many boxes just below the confidence threshold -> "Uncertain" next to the score
"""
from __future__ import annotations

from typing import Iterable, Sequence

from src.config import (DAMAGE_SCALE, DAMAGE_WEIGHTS, SCORE_BANDS, UNCERTAIN_MIN_BOXES,
                        UNCERTAIN_MIN_FRAME_SHARE)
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


# Plain "WARNING", no emoji: a Windows console that is not UTF-8 would crash on it.
UNCERTAIN_TEXT = "WARNING - Uncertain: possible damage the model isn't sure about"


def image_warning(n_uncertain: int) -> str | None:
    """Warning text when one image has many weak boxes, else None. The score itself is not changed."""
    if n_uncertain < UNCERTAIN_MIN_BOXES:
        return None
    return f"{UNCERTAIN_TEXT} ({n_uncertain} weak detections not counted in the score)."


def video_warning(uncertain_per_frame: Sequence[int]) -> str | None:
    """Same for a video: warn when enough of the checked frames have at least one weak box.

    We count frames, not boxes, so one messy frame can't trigger it for the whole clip.
    """
    frames = sum(1 for n in uncertain_per_frame if n > 0)
    if not uncertain_per_frame or frames / len(uncertain_per_frame) < UNCERTAIN_MIN_FRAME_SHARE:
        return None
    return f"{UNCERTAIN_TEXT} (weak detections in {frames} of {len(uncertain_per_frame)} checked frames)."
