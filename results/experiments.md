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
5. Run A (India only) answers whether the other countries' data helped: see "Run A vs Run B" below.

## Run A: India only → India test

Same notebook code and settings as Run B; only the training data changes.

| setting | value |
|---|---|
| model | `yolo26n.pt` (YOLO26 nano, COCO-pretrained), 2.5 M parameters |
| train on | India images of RDD2022 `train/` minus a 10% validation cut: 5,861 images |
| validation | 641 India images (10% of India `train/`, seed 42) |
| epochs / patience | 50 / 10 (early stopping never triggered) |
| imgsz / batch / seed | 640 / 32 / 42, `deterministic=True` |
| hardware / software | Kaggle Tesla T4; Ultralytics 8.4.233, torch 2.11.0+cu130 |
| time | training 0.712 h (whole Phase 3 notebook, incl. Run C: 4,403.9 s) |
| date | 2026-12-11 |
| Kaggle notebook | `gmohnishkrishna/notebook9c147aaad9` (private) |

### Test: India images of RDD2022 `val/` (1,204 images, 1,079 boxes), the same test as Run B

| class | images | instances | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| longitudinal_crack | 163 | 225 | 0.351 | 0.431 | 0.383 | 0.155 |
| transverse_crack | 8 | 8 | 0.113 | 0.125 | 0.052 | 0.007 |
| alligator_crack | 270 | 322 | 0.484 | 0.661 | 0.610 | 0.283 |
| pothole | 251 | 524 | 0.421 | 0.481 | 0.448 | 0.178 |
| **all** |  | 1079 | 0.342 | 0.425 | **0.373** | 0.156 |

### Test: all countries of RDD2022 `val/` (5,757 images, 8,327 boxes)

| class | images | instances | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| longitudinal_crack | 2024 | 3933 | 0.261 | 0.146 | 0.112 | 0.044 |
| transverse_crack | 1185 | 1798 | 0.139 | 0.022 | 0.019 | 0.004 |
| alligator_crack | 1264 | 1591 | 0.435 | 0.233 | 0.235 | 0.098 |
| pothole | 565 | 1005 | 0.229 | 0.325 | 0.187 | 0.074 |
| **all** |  | 8327 | 0.266 | 0.182 | **0.138** | 0.055 |

### Training progress (validation set, 641 India images)
- Epoch 1: mAP50 0.085. Best: mAP50 **0.390 at epoch 35**. Epoch 50: 0.370. `best.pt` re-validated: mAP50 0.386, mAP50-95 0.175.
- Validation box loss was lowest at epoch 40 (1.886) and rose to 2.037 by epoch 50, while training box loss kept
  falling (2.044 → 1.639). That is **overfitting**: with only 5,861 images the model starts memorising after ~35–40 epochs.

### Files
- `models/best_A_india.pt` (not in git)
- `results/A_india_yolo26n/`: `results.csv`, `results.png`, confusion matrices, PR/F1 curves, `val_batch*` images,
  `args.yaml`, `config.json`, `metrics/` (two test tables + `splits.txt`)

## Run A vs Run B (same India test)

| | Run A (India only, 5,861 imgs) | Run B (all countries, 29,365 imgs) |
|---|---|---|
| India test mAP50 | **0.373** | 0.370 |
| India test mAP50-95 | 0.156 | **0.166** |
| India test precision / recall | 0.342 / **0.425** | **0.416** / 0.343 |
| pothole mAP50 (India) | **0.448** | 0.436 |
| all-country test mAP50 | 0.138 | **0.571** |
| training time (T4) | **0.712 h** | 3.769 h |

## Run C: both models on BharatPotHole (a different Indian dataset)

BharatPotHole has one class (pothole), mapped to our class 3. Test split: 662 images, 1,150 pothole boxes.
Only the pothole row is meaningful here.

| model | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Run A (India only) | 0.128 | 0.0278 | 0.013 | 0.00566 |
| Run B (all countries) | 0.0486 | 0.0957 | 0.0248 | 0.00959 |

**Both models almost completely fail on BharatPotHole.** Possible reasons (not yet proven):
1. **Domain shift**: dashcam frames from a different camera, with lots of sky and roadside, and many potholes are
   water-filled puddles. RDD2022 India photos are taken pointing at the road.
2. **Very small boxes**: sample labels are only about 2–7% of the image wide (e.g. `0.033 × 0.020`), much smaller
   than typical RDD2022 potholes.
3. **Labelling style**: the dataset was profiled and sample images with their boxes drawn
   (`docs/samples/bharatpothole/`) show the boxes on the right spots, so a broken label conversion looks unlikely,
   but different annotators mark "pothole" differently (e.g. puddles at the road edge).

## Findings (Phase 3)
1. **More data from other countries did not help on Indian roads**: India test mAP50 is 0.373 (A) vs 0.370 (B),
   a difference far too small to call a win. B is slightly better on the stricter mAP50-95 (0.166 vs 0.156).
2. **The two models make different kinds of mistakes**: A finds more damage (recall 0.425 vs 0.343) but raises more
   false alarms (precision 0.342 vs 0.416).
3. **An India-only model does not generalise**: on the all-country test A drops to mAP50 0.138, while B gets 0.571.
   B is the better general model and is the one the app uses (`models/best.pt`).
4. **Neither model works on a different Indian dataset** (Run C, mAP50 ≤ 0.025). A good score on one test set does
   not mean the model works on any Indian road; a real deployment would need training data from its own camera.
5. **Run A overfits after about epoch 35–40** (val loss rises, train loss falls). Early stopping with a smaller
   patience, or more augmentation, would help a small dataset like India-only.

## Failure analysis (Run A model, India test, conf 0.35, IoU ≥ 0.5)

Over all 1,204 images: found 371 of 1,079 labels (pothole 142/524, alligator 170/322, longitudinal 59/225,
transverse 0/8) with 165 false alarms. 20 worst images, grouped by reason (details in `results/failures/README.md`):

| reason | images |
|---|---|
| Box grouping / size disagreement (model boxes a damaged area differently from the labeller) | 7 |
| Low contrast (dust, haze, faded or unpaved road) | 4 |
| Look-alikes (lane markings, repair patches, stains) | 3 |
| Shadows | 2 |
| Class confusion (thin cracks called alligator, etc.) | 2 |
| Small / far damage | 1 |
| Motion blur | 1 |

## App test on the pothole-videos clips (Run B model, CPU, every 5th frame)

| clip | length | frames checked | frames with a box (conf 0.35) | boxes (conf 0.35) | frames with a box (conf 0.15) | video score |
|---|---|---|---|---|---|---|
| `cityRoad_potHoles.mp4` (dashcam, city) | 21.9 s | 105 | 23 | 23 (17 alligator, 5 longitudinal, 1 pothole) | 40 | 98.7 Good |
| `cityRoad_potHoles-side.mp4` (camera low, beside the wheel) | 24.3 s | 122 | 1 | 1 pothole | 4 | 99.9 Good |
| `ruralRoad_potHoles.mp4` (high view, road full of water-filled potholes) | 8.1 s | 41 | 1 | 1 pothole | 18 (30 pothole boxes) | 99.8 Good |

- Model: `models/best.pt` (Run B), the app's defaults: confidence 0.35, every 5th frame, CPU.
- **The app works end to end**: upload, processing, annotated WebM video that plays in the browser, score, CSV,
  damage-over-time chart. The app's numbers matched a separate script run exactly (23 boxes in 105 frames).
- **The detector mostly misses the damage in these clips.** The rural road is plainly wrecked, yet the model
  finds 1 pothole in 41 checked frames and the road scores **99.8 "Good"**. Lowering the confidence to 0.15 finds
  far more (30 pothole boxes), so the model "sees" something but is not confident.
- Why: same domain shift as BharatPotHole. These are low-resolution (640×360) stock clips filmed from a high or
  side-on angle, with water-filled potholes; RDD2022 photos are taken from a car pointing at the road.
- So the **health score is only as good as the detector**: a missed pothole costs nothing. On roads that do not
  look like the training data the score is too optimistic.
