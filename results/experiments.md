# Experiments

All numbers below are copied exactly from the Kaggle run logs. Nothing is rounded up or estimated.

## Run B: all countries → India test (baseline)

**Settings** (from the notebook's config cell, also in `config.json` inside the export):

| setting | value |
|---|---|
| model | `yolo26n.pt` (YOLO26 nano, COCO-pretrained), 2.5 M parameters |
| train on | RDD2022 `train/` (all countries) minus a 10% validation cut: 29,365 images |
| validation | 3,263 images (10% of `train/`, seed 42) |
| epochs / patience | 50 / 10 (early stopping never triggered, so all 50 ran) |
| imgsz / batch / seed | 640 / 32 / 42, `deterministic=True` |
| hardware | Kaggle, 1× Tesla T4 (GPU T4 x2 machine, `device=0`) |
| software | Ultralytics 8.4.233, torch 2.11.0+cu130, Python 3.13.16 |
| time | training 3.769 h; whole notebook 15,354 s (incl. ~25 min to shrink images) |
| date | 2026-12-11 |
| Kaggle notebook | `gmohnishkrishna/potholespotter-run-b-train`, version 1 (private) |

### Test: India images of RDD2022 `val/` (1,204 images, 1,079 boxes)

| class | images | instances | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| longitudinal_crack | 163 | 225 | 0.541 | 0.382 | 0.406 | 0.188 |
| transverse_crack | 8 | 8 | 0.000 | 0.000 | 0.050 | 0.018 |
| alligator_crack | 270 | 322 | 0.585 | 0.581 | 0.589 | 0.278 |
| pothole | 251 | 524 | 0.539 | 0.409 | 0.436 | 0.181 |
| **all** |  | 1079 | 0.416 | 0.343 | **0.370** | 0.166 |

⚠️ Only **8 transverse cracks** in the India test set, so that row is not a reliable score. It also pulls the
"all" average down, because "all" is the plain mean of the 4 classes.

### Test: all countries of RDD2022 `val/` (5,757 images, 8,327 boxes), for reference

| class | images | instances | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| longitudinal_crack | 2024 | 3933 | 0.636 | 0.515 | 0.558 | 0.309 |
| transverse_crack | 1185 | 1798 | 0.616 | 0.564 | 0.580 | 0.291 |
| alligator_crack | 1264 | 1591 | 0.688 | 0.621 | 0.679 | 0.367 |
| pothole | 565 | 1005 | 0.634 | 0.384 | 0.466 | 0.208 |
| **all** |  | 8327 | 0.643 | 0.521 | **0.571** | 0.294 |

### Training progress (validation set, 3,263 images)
- After epoch 1: mAP50 0.262. After epoch 50: mAP50 0.579. `best.pt` re-validated: mAP50 0.578, mAP50-95 0.300.
- Over the last 8 epochs, mAP50 only moved from 0.573 to 0.579, so the model was close to its limit for these settings.

### Speed
- GPU (T4): 4.6 ms inference per image on the India test (from the evaluation log).
- CPU (laptop, Intel Core i7-1360P, torch 2.15.0+cpu), `models/best.pt`, imgsz 640, 10 sample road images
  × 5 passes after a warm-up: **inference median 51.5 ms** (max 77.1 ms); **end to end median 58.1 ms**
  (max 86.0 ms), covering load + resize + model + NMS. SPEC NFR-1 target is < 1 s per image, so it passes.

### Files
- `models/best.pt` (5.5 MB, not in git, see `.gitignore`)
- `results/B_all_yolo26n/`: `results.csv` (loss and mAP per epoch), `results.png` (training curves),
  confusion matrices, PR/F1 curves, `val_batch*_pred.jpg` vs `*_labels.jpg`, `args.yaml`, `config.json`,
  `metrics/` (the two test tables + `splits.txt`)

### Findings (Run B)
1. On Indian roads the model scores mAP50 **0.370**, much lower than **0.571** on the all-country test, so
   Indian roads are harder for a model trained mostly on other countries (only 6,502 of 32,628 `train/` images are Indian).
2. Part of that gap is the 8-example transverse-crack class. Without it, the 3 other India classes score
   0.406 / 0.589 / 0.436, still clearly below their all-country scores (0.558 / 0.679 / 0.466).
3. **Potholes have the lowest recall of any well-sampled class** (0.409 India, 0.384 all-country): the model
   misses about 6 in 10 potholes at its default settings. When it does flag one, it's right about 54–63% of the time.
4. Alligator cracks are the easiest class everywhere (mAP50 0.589 India, 0.679 all-country).
5. Run A (India only) will show whether the other countries' data helped or hurt on Indian roads.
