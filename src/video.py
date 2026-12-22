"""Process a video: detect damage on every Nth frame and write an annotated video.

- Read frames with OpenCV; run `detect` only on every `frame_step`-th frame (CPU is slow).
- Reuse the last boxes on skipped frames so the output video does not flicker.
- Return all detections (with frame numbers) for counts over time and the CSV report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2

from src.config import DEFAULT_CONFIDENCE, DEFAULT_FRAME_STEP, MAX_VIDEO_SECONDS
from src.detector import Detection, detect_with_uncertain, draw
from src.scoring import health_score, video_score, video_warning

# WebM/VP8 plays in every browser and works with the OpenCV pip wheel.
# (H.264 .mp4 needs an extra OpenH264 DLL on Windows, so we avoid it.)
OUTPUT_FOURCC = "VP80"
OUTPUT_SUFFIX = ".webm"


@dataclass
class VideoResult:
    fps: float
    n_frames: int
    frames: list[tuple[int, list[Detection]]] = field(default_factory=list)  # processed frames only
    frame_scores: list[float] = field(default_factory=list)
    uncertain_counts: list[int] = field(default_factory=list)  # weak boxes per processed frame
    output_path: Optional[Path] = None

    @property
    def score(self) -> float:
        return video_score(self.frame_scores)

    @property
    def warning(self) -> Optional[str]:
        return video_warning(self.uncertain_counts)

    @property
    def all_detections(self) -> list[Detection]:
        return [d for _, dets in self.frames for d in dets]


def video_info(path: str | Path) -> tuple[float, int, int, int]:
    """(fps, frame count, width, height) without decoding the whole video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # some files report 0 fps; assume 30
    info = (fps, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def frames_to_process(n_frames: int, frame_step: int) -> list[int]:
    """Frame numbers the model runs on: 0, step, 2*step, ..."""
    if frame_step < 1:
        raise ValueError("frame_step must be at least 1")
    return list(range(0, n_frames, frame_step))


def process_video(model, in_path: str | Path, out_path: str | Path,
                  conf: float = DEFAULT_CONFIDENCE, frame_step: int = DEFAULT_FRAME_STEP,
                  max_seconds: float = MAX_VIDEO_SECONDS,
                  progress: Callable[[float], None] | None = None) -> VideoResult:
    """Detect on every `frame_step`-th frame and write an annotated copy of the video to `out_path`."""
    fps, n_frames, w, h = video_info(in_path)
    if n_frames / fps > max_seconds:
        raise ValueError(f"Video is {n_frames / fps:.0f} s long; the limit is {max_seconds:.0f} s.")

    out_path = Path(out_path).with_suffix(OUTPUT_SUFFIX)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*OUTPUT_FOURCC), fps, (w, h))
    result = VideoResult(fps=fps, n_frames=n_frames, output_path=out_path)

    cap = cv2.VideoCapture(str(in_path))
    last: list[Detection] = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % frame_step == 0:
            last, uncertain = detect_with_uncertain(model, frame, conf)
            result.frames.append((i, last))
            result.frame_scores.append(health_score(last, w, h))
            result.uncertain_counts.append(len(uncertain))
        writer.write(draw(frame, last))  # skipped frames reuse the last boxes -> no flicker
        i += 1
        if progress and n_frames:
            progress(min(1.0, i / n_frames))
    cap.release()
    writer.release()
    result.n_frames = i  # the real count; the header's count can be slightly off
    return result


def main() -> None:
    import argparse

    from src.config import MODEL_PATH
    from src.detector import load_model
    from src.report import count_by_class, to_csv, to_rows
    from src.scoring import band

    p = argparse.ArgumentParser(description="Detect road damage in a video and write an annotated copy.")
    p.add_argument("video")
    p.add_argument("--out", help="annotated video path (.webm); default: <video>_boxes.webm next to the input")
    p.add_argument("--csv", help="optional path for the per-detection CSV report")
    p.add_argument("--weights", default=MODEL_PATH)
    p.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE)
    p.add_argument("--step", type=int, default=DEFAULT_FRAME_STEP, help="run the model on every Nth frame")
    p.add_argument("--max-seconds", type=float, default=MAX_VIDEO_SECONDS)
    args = p.parse_args()

    src_path = Path(args.video)
    out = Path(args.out) if args.out else src_path.with_name(src_path.stem + "_boxes" + OUTPUT_SUFFIX)
    model = load_model(args.weights)
    r = process_video(model, src_path, out, args.conf, args.step, args.max_seconds,
                      progress=lambda f: print(f"\r{f:5.0%}", end="", flush=True))
    print()
    dets = r.all_detections
    with_boxes = sum(1 for _, d in r.frames if d)
    print(f"{len(r.frames)} frames checked (every {args.step}th of {r.n_frames}), {with_boxes} with at least one box")
    print("detections per class (same damage seen in several frames counts each time):", count_by_class(dets))
    print(f"Road health score (average over checked frames): {r.score:.1f} ({band(r.score)[0]})")
    if r.warning:
        print(r.warning)
    print("saved", r.output_path)
    if args.csv:
        Path(args.csv).write_text(to_csv(to_rows(r.frames)), encoding="utf-8")
        print("saved", args.csv)


if __name__ == "__main__":
    main()
