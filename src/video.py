"""Process a video: detect damage on every Nth frame and write an annotated video.

Plan (built in Phase 4):
- Read frames with OpenCV; run `detect` only on every `frame_step`-th frame (CPU is slow).
- Reuse the last boxes on skipped frames so the output video does not flicker.
- Return all detections (with frame numbers) for counts over time and the CSV report.
"""
