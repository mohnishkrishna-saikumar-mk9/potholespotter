"""Run the trained YOLO model on one image.

- `load_model(path)` loads `best.pt` ONCE (loading is slow; detecting is fast).
- `detect(model, image, conf)` returns a list of `Detection` objects.
- `draw(image, detections)` returns a copy of the image with coloured boxes.
- `python -m src.detector path/to/image.jpg` prints the detections.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import CLASS_COLORS_BGR, CLASS_NAMES, DEFAULT_CONFIDENCE, MODEL_PATH, UNCERTAIN_CONFIDENCE


@dataclass
class Detection:
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels (top-left, bottom-right)

    @property
    def class_name(self) -> str:
        return CLASS_NAMES[self.class_id]


def load_model(path: str | Path = MODEL_PATH):
    """Load YOLO weights. Imported here so tests that never load a model don't need ultralytics."""
    from ultralytics import YOLO

    if not Path(path).exists():
        raise FileNotFoundError(f"No model at {path}. Put best.pt in models/ (see models/README.md).")
    return YOLO(str(path))


def to_detections(xyxy: np.ndarray, cls: np.ndarray, conf: np.ndarray) -> list[Detection]:
    """Turn the model's three parallel arrays into a list of Detection objects, most confident first."""
    dets = [Detection(int(c), float(p), tuple(float(v) for v in box))
            for box, c, p in zip(xyxy, cls, conf)]
    return sorted(dets, key=lambda d: d.confidence, reverse=True)


def detect(model, image_bgr: np.ndarray, conf: float = DEFAULT_CONFIDENCE) -> list[Detection]:
    """Detect road damage in one BGR image (as OpenCV loads it)."""
    result = model.predict(image_bgr, conf=conf, verbose=False)[0]
    boxes = result.boxes
    return to_detections(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy())


def detect_with_uncertain(model, image_bgr: np.ndarray,
                          conf: float = DEFAULT_CONFIDENCE) -> tuple[list[Detection], list[Detection]]:
    """(detections at or above conf, weaker "uncertain" ones down to UNCERTAIN_CONFIDENCE).

    The model runs once at the lower confidence and we split its boxes, so this costs no extra time.
    """
    dets = detect(model, image_bgr, min(conf, UNCERTAIN_CONFIDENCE))
    return [d for d in dets if d.confidence >= conf], [d for d in dets if d.confidence < conf]


def draw(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw each box with its class colour and a 'name 0.87' label. Does not change the input."""
    out = image_bgr.copy()
    thick = max(2, round(max(out.shape[:2]) / 400))  # thicker lines on big images
    for d in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        color = CLASS_COLORS_BGR[d.class_id]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = f"{d.class_name} {d.confidence:.2f}"
        scale = thick / 3
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        ty = max(y1, th + 4)  # keep the label inside the image when the box touches the top
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 2, ty), color, -1)
        cv2.putText(out, label, (x1 + 1, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Detect road damage in one image.")
    p.add_argument("image")
    p.add_argument("--weights", default=MODEL_PATH)
    p.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE)
    p.add_argument("--save", help="optional path to save the image with boxes")
    args = p.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")
    model = load_model(args.weights)
    dets, uncertain = detect_with_uncertain(model, image, args.conf)

    from src.scoring import band, health_score, image_warning  # local import: scoring imports Detection from here
    print(f"{len(dets)} detections in {args.image} ({image.shape[1]}x{image.shape[0]})")
    for d in dets:
        print(f"  {d.class_name:<19} conf {d.confidence:.2f}  box {tuple(round(v) for v in d.box)}")
    score = health_score(dets, image.shape[1], image.shape[0])
    print(f"Road health score: {score:.1f} ({band(score)[0]})")
    warning = image_warning(len(uncertain))
    if warning:
        print(warning)
    if args.save:
        cv2.imwrite(args.save, draw(image, dets))
        print("saved", args.save)


if __name__ == "__main__":
    main()
