---
title: PotholeSpotter
emoji: 🛣️
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: YOLO road-damage detector (potholes + 3 crack types)
---

# PotholeSpotter

Upload a road photo or a short dashcam video. A YOLO26-nano model finds potholes and three kinds of cracks,
and the app gives the road a 0–100 health score.

- Model: YOLO26n fine-tuned on RDD2022 (all countries), 50 epochs. India test mAP50 0.370, all-country 0.571.
- Runs on CPU, so videos are limited to 60 s and only every 5th frame is checked by default.
- Honest limits (see the Results page): it misses many potholes on roads that look different from its training
  photos (other camera angles, water-filled holes), and the score only counts what the model detects.
