"""Run the trained YOLO model on one image.

Plan (built in Phase 4):
- `load_model(path)` loads `best.pt` ONCE (loading is slow; detecting is fast).
- `detect(image, conf)` returns a list of `Detection` objects:
  class_id, class_name, confidence, box (x1, y1, x2, y2 in pixels).
- Running `python -m src.detector path/to/image.jpg` prints the detections.
"""
