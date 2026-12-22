# Experiments

All numbers below are copied exactly from the Kaggle run logs. Nothing is rounded up or estimated.

## Summary of all runs

All models are YOLO26 nano (2.5 M parameters). mAP50 is the main score (0 to 1, higher is better). The sections below
have the settings and per-class numbers of each run.

| Run | Train on | Test on | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| A | India only (5,861 imgs) | India test (1,204 imgs) | **0.373** | 0.156 | 0.342 | 0.425 |
| A | India only | All-country test (5,757 imgs) | 0.138 | 0.055 | 0.266 | 0.182 |
| B | All countries (29,365 imgs) | India test (1,204 imgs) | **0.370** | 0.166 | 0.416 | 0.343 |
| B | All countries | All-country test (5,757 imgs) | **0.571** | 0.294 | 0.643 | 0.521 |
| C | Run A model | BharatPotHole test (662 imgs, potholes only) | 0.013 | 0.00566 | 0.128 | 0.0278 |
| C | Run B model | BharatPotHole test (662 imgs, potholes only) | 0.0248 | 0.00959 | 0.0486 | 0.0957 |
| D | Run B fine-tuned on 395 BharatPotHole + 395 India imgs | BharatPotHole test | 0.068 | 0.023 | 0.198 | 0.087 |
| D | (same) | India test (1,204 imgs) | 0.346 | 0.155 | 0.396 | 0.312 |
| B | Run B model | BharatPotHole **video-split** test (1,142 imgs, 25 videos) | 0.028 | 0.009 | 0.071 | 0.098 |
| D2 | Run B fine-tuned on 5,161 BharatPotHole (by video) + 5,161 India imgs | BharatPotHole video-split test | **0.206** | 0.076 | 0.329 | 0.252 |
| D2 | (same) | India test (1,204 imgs) | 0.365 | 0.161 | 0.652 | 0.332 |
| D2 | (same) | All-country test (5,757 imgs) | 0.467 | 0.229 | 0.558 | 0.456 |
| D3 | Run B fine-tuned on 5,161 BharatPotHole (by video) + 5,161 all-country imgs | BharatPotHole video-split test | 0.185 | 0.066 | 0.353 | 0.198 |
| D3 | (same) | India test (1,204 imgs) | 0.332 | 0.144 | 0.376 | 0.322 |
| D3 | (same) | All-country test (5,757 imgs) | 0.532 | 0.266 | 0.596 | 0.506 |
| E | Same data as D2, image size 960 | BharatPotHole video-split test | **0.222** | 0.078 | 0.364 | 0.270 |
| E | (same) | India test (1,204 imgs) | 0.385 | 0.178 | 0.398 | 0.387 |
| E | (same) | All-country test (5,757 imgs) | 0.443 | 0.202 | 0.523 | 0.442 |
| F1 | Same data as D2 + 2,929 wet-pothole imgs (image size 640) | BharatPotHole video-split test | **0.222** | 0.074 | 0.356 | 0.241 |
| F1 | (same) | India test (1,204 imgs) | 0.371 | 0.159 | 0.642 | 0.337 |
| F1 | (same) | All-country test (5,757 imgs) | 0.321 | 0.145 | 0.501 | 0.337 |
| F2 | Same as E, with stronger augmentation | BharatPotHole video-split test | 0.181 | 0.059 | 0.312 | 0.212 |
| F2 | (same) | India test (1,204 imgs) | 0.341 | 0.140 | 0.307 | 0.372 |
| F2 | (same) | All-country test (5,757 imgs) | 0.423 | 0.185 | 0.518 | 0.423 |

Per class, Run B on the India test (mAP50): longitudinal 0.406 · transverse 0.050 (only 8 examples, unreliable) ·
alligator 0.589 · pothole 0.436.

### Main findings
1. **Extra data from other countries did not help on Indian roads.** India-only (A) 0.373 vs all-countries (B)
   0.370 mAP50 on the same India test: a tie. A finds more (recall 0.425 vs 0.343) but raises more false alarms
   (precision 0.342 vs 0.416).
2. **B is the better general model.** On the all-country test A drops to 0.138 while B gets 0.571, so
   Run B is the model to use outside India (`models/run_b_all_countries.pt`).
3. **Both models fail on a different Indian dataset** (BharatPotHole, mAP50 0.013 / 0.0248) **and on the demo
   videos.** These show small, far-away, often water-filled potholes from other camera angles, unlike RDD2022's
   road-facing photos. Doing well on one test set doesn't mean the model works on any Indian road.
4. **Potholes are often missed**: B finds about 4 in 10 on the India test (recall 0.409). Alligator cracks are the
   easiest class. Transverse cracks have only 8 India test examples, so that score is unreliable.
5. **Small data overfits sooner**: A's validation mAP50 peaked at epoch 35 (0.390) and its validation loss rose
   after epoch 40. B was still slowly improving at epoch 50.
6. **The biggest failure group is box grouping** (7 of 20): the model finds the damage but boxes it differently
   from the labeller, which IoU ≥ 0.5 counts as both a miss and a false alarm.
7. **BharatPotHole's own splits leak** (Run D): 89 of its 93 test videos also appear in its train split. After
   removing those frames, fine-tuning on the 395 clean frames raised BharatPotHole mAP50 from 0.0248 to 0.068 but
   cost some RDD India accuracy (0.370 → 0.346). Still poor: recall stays under 0.1. Details in
   [Run D below](#run-d-fine-tune-run-b-on-bharatpothole--india-rdd2022-phase-8).
8. **Re-splitting by video fixed it** (Run D2): with all 7,074 frames split by video (no leakage), fine-tuning took
   BharatPotHole mAP50 from 0.028 (Run B) to 0.206 on the same test, with almost no loss on the India test
   (0.370 → 0.365). Same settings as Run D: the data made the difference.
   **But it forgot other countries:** all-country mAP50 fell from 0.571 to 0.467, because every replay image was
   Indian. D2 is an India specialist (`models/best.pt`); Run B stays the general model (`models/run_b_all_countries.pt`).
9. **Replaying all countries is a trade-off, not a free fix** (Run D3): the all-country score recovered from 0.467 to
   0.532 (Run B 0.571), but both Indian tests got worse than D2 (BharatPotHole 0.206 → 0.185, India 0.365 → 0.332).
   With the same number of replay images, reminding the model of more countries means fewer Indian ones.
10. **Bigger images and wet potholes each gave only a small gain** (Runs E and F1): both took BharatPotHole from 0.206 to
    0.222. Image size 960 (E) needs about 1.7 to 2 times the CPU time. The wet-pothole images (F1) made the model forget
    much more outside India (all-country 0.467 → 0.321).
11. **Stronger augmentation made it worse** (Run F2): below E on all three tests (BharatPotHole 0.222 → 0.181).
12. **Run D2 is still the best model for Indian roads.** On validation it is level with F1 and ahead of E and F2, it
    forgets less than all three, and it needs half of E's CPU time. Good data gave the big gain; the later changes didn't.

### Pictures

**Training curves (Run B):** losses go down, validation mAP goes up and flattens near epoch 50.
![Run B training curves](B_all_yolo26n/results.png)

**Confusion matrix (Run B, normalised):** how often each true class is predicted as each class; the last
column/row is "background" (missed damage / false alarms).

<img src="B_all_yolo26n/confusion_matrix_normalized.png" width="600" alt="Run B confusion matrix">

**Human labels vs model predictions on Indian validation roads (Run A):**

| labels (ground truth) | model predictions |
|---|---|
| ![labels](A_india_yolo26n/val_batch0_labels.jpg) | ![predictions](A_india_yolo26n/val_batch0_pred.jpg) |

**Failure analysis:** the 20 India test images where the model did worst (10 most misses, 10 most false
alarms), each looked at and given a reason. Thick green = missed label, thick red = false alarm, thin boxes =
correct matches. All 20 images and the table are in [results/failures/](failures/README.md).

| found some, missed many (box grouping) | lane markings called cracks | pothole texture called alligator |
|---|---|---|
| ![](failures/failure_03_India_009856.jpg) | ![](failures/failure_16_India_008254.jpg) | ![](failures/failure_20_India_009171.jpg) |

| reason | images |
|---|---|
| Box grouping / size disagreement (model boxes a damaged area differently from the labeller) | 7 |
| Low contrast (dust, haze, faded or unpaved road) | 4 |
| Look-alikes (lane markings, repair patches, stains) | 3 |
| Shadows | 2 |
| Class confusion (thin cracks called alligator, etc.) | 2 |
| Small / far damage | 1 |
| Motion blur | 1 |

In 4 images some "false alarms" look like real damage that was never labelled.

**A clear miss (Run B, before fine-tuning):** one pothole box on a badly damaged rural road.

<img src="../docs/screenshots/video_miss_rural_road.jpg" width="560" alt="Rural clip: one box on a road full of potholes">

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
- `models/best.pt` (5.5 MB, committed to the repo)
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
   B is the better general model and is the shipped model (`models/best.pt`).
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

## Video test on the pothole-videos clips (Run B model, CPU, every 5th frame)

| clip | length | frames checked | frames with a box (conf 0.35) | boxes (conf 0.35) | frames with a box (conf 0.15) | video score |
|---|---|---|---|---|---|---|
| `cityRoad_potHoles.mp4` (dashcam, city) | 21.9 s | 105 | 23 | 23 (17 alligator, 5 longitudinal, 1 pothole) | 40 | 98.7 Good |
| `cityRoad_potHoles-side.mp4` (camera low, beside the wheel) | 24.3 s | 122 | 1 | 1 pothole | 4 | 99.9 Good |
| `ruralRoad_potHoles.mp4` (high view, road full of water-filled potholes) | 8.1 s | 41 | 1 | 1 pothole | 18 (30 pothole boxes) | 99.8 Good |

- Model: `models/best.pt` (Run B), default settings: confidence 0.35, every 5th frame, CPU.
- The video pipeline works end to end (annotated WebM video, score, CSV); the numbers were checked twice
  (23 boxes in 105 frames on the city clip). (The Streamlit UI used for this test was later removed.)
- **The detector mostly misses the damage in these clips.** The rural road is plainly wrecked, yet the model
  finds 1 pothole in 41 checked frames and the road scores **99.8 "Good"**. Lowering the confidence to 0.15 finds
  far more (30 pothole boxes), so the model "sees" something but is not confident.
- Why: same domain shift as BharatPotHole. These are low-resolution (640×360) stock clips filmed from a high or
  side-on angle, with water-filled potholes; RDD2022 photos are taken from a car pointing at the road.
- So the **health score is only as good as the detector**: a missed pothole costs nothing. On roads that do not
  look like the training data the score is too optimistic.

## Run D: fine-tune Run B on BharatPotHole + India RDD2022 (Phase 8)

Kaggle notebook `potholespotter-run-d-finetune`, version 1, GPU Tesla T4. Scripts from commit `c2be743`.
Total run 2159.2 s, of which training 0.042 h (14 epochs).

| setting | value |
|---|---|
| start weights | Run B `best.pt` |
| optimizer / lr0 | SGD / 0.001 (Run B: SGD / 0.01) |
| epochs / patience | 30 / 8 (stopped early after 14; best epoch 6) |
| imgsz / batch / seed | 640 / 32 / 42 |
| train | 395 BharatPotHole frames + 395 RDD2022 India train images (seed 42) |
| val (picks the best epoch) | 69 BharatPotHole frames + 641 RDD2022 India val images |

### Leakage check: BharatPotHole's own splits share videos
BharatPotHole images are frames of videos. Its official train / valid / test splits are **not** split by video:

| | train | valid | test |
|---|---|---|---|
| videos | 153 | 112 | 93 |
| test videos also in this split | **89 of 93** | **85 of 93** | – |

So a model trained on the official train split would be tested on frames of videos it has already seen. Run D
dropped every frame whose video is in test: **4,672 of 5,067 train frames and 1,276 of 1,345 valid frames**.
Afterwards train and valid share 0 videos with test. The test split itself was not changed (662 images,
1,150 pothole boxes), so the score below compares fairly with Run C. Only 395 BharatPotHole training
frames (64 videos) were left.

### Test: BharatPotHole test (662 images, 1,150 potholes)

| model | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Run B (Run C result) | 0.0486 | 0.0957 | 0.0248 | 0.00959 |
| **Run D** | 0.198 | 0.087 | **0.068** | 0.023 |

### Test: India images of RDD2022 `val/` (1,204 images, 1,079 boxes): did it forget?

| class | Run B mAP50 | Run D precision | Run D recall | Run D mAP50 | Run D mAP50-95 |
|---|---|---|---|---|---|
| longitudinal_crack | 0.406 | 0.537 | 0.329 | 0.354 | 0.165 |
| transverse_crack (8 boxes) | 0.050 | 0.000 | 0.000 | 0.076 | 0.035 |
| alligator_crack | 0.589 | 0.563 | 0.522 | 0.555 | 0.254 |
| pothole | 0.436 | 0.482 | 0.397 | 0.399 | 0.167 |
| **all** | **0.370** | 0.396 | 0.312 | **0.346** | 0.155 (B: 0.166) |

### Findings (Run D)
1. **BharatPotHole improved, but is still very poor.** mAP50 went from 0.0248 to 0.068. Precision rose from
   0.0486 to 0.198, but recall stayed under 0.1: the model still misses more than 9 of 10 potholes.
2. **Some forgetting on the old domain.** India test mAP50 fell from 0.370 to 0.346 (−0.024), on every class
   except transverse (8 boxes, unreliable). The fine-tune traded a little RDD accuracy for a little
   BharatPotHole accuracy.
3. **The biggest finding is the leakage.** 89 of BharatPotHole's 93 test videos also appear in its train split.
   Any score from training on the official split would mostly measure memory of those videos. After removing
   them, very little clean training data is left (395 frames).
4. **The validation set did not measure the target.** 641 of the 710 validation images were RDD India, so "best
   epoch" (epoch 6) was picked mainly by India performance. Validation mAP50 barely moved (0.305 at epoch 1,
   0.335 at epoch 6). Early stopping saw no gain after epoch 6, which fits too.
5. **Next:** a cleaner, larger in-domain training set matters more than the training settings. Options: re-split
   BharatPotHole by video (train / val / test videos kept apart) to use all 7,074 frames, then report on that
   new test split. Or keep this test and add other in-domain data (e.g. MWPD, Run F). Run E (imgsz 960) on only
   395 frames is unlikely to tell us much.

## Run D2: BharatPotHole re-split by video, then fine-tune Run B (Phase 8)

Kaggle notebook `potholespotter-run-d2-video-split`, version 1, GPU Tesla T4. Scripts from commit `cccf98d`.
Total run 4501.4 s, of which training 0.657 h (26 epochs, stopped early; best epoch 18).

Why: Run D showed BharatPotHole's official splits leak (89 of 93 test videos also in train), and removing the
leaking frames left only 395 to train on. D2 pools all 7,074 frames and splits them **by video** (70 / 15 / 15
of the videos, seed 42), so every frame is used and no video is in two splits.

| setting | value |
|---|---|
| start weights | Run B `best.pt` |
| optimizer / lr0 | SGD / 0.001 |
| epochs / patience | 30 / 8 (stopped after 26; best epoch 18) |
| imgsz / batch / seed | 640 / 32 / 42 |
| train | 5,161 BharatPotHole frames (113 videos) + 5,161 RDD2022 India train images |
| val | 771 BharatPotHole frames (24 videos) + 641 RDD2022 India val images (all there are; 771 asked) |
| test | 1,142 BharatPotHole frames (25 videos), 2,305 pothole boxes; videos shared with train/val: 0 |

### Test: new BharatPotHole test (by video: 1,142 images, 2,305 potholes)
Both models on the **same** new test, so this is a fair before/after.

| model | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Run B (before) | 0.071 | 0.098 | 0.028 | 0.009 |
| **Run D2 (after)** | 0.329 | 0.252 | **0.206** | 0.076 |

### Test: India images of RDD2022 `val/` (1,204 images, 1,079 boxes): did it forget?

| class | Run B mAP50 | Run D2 precision | Run D2 recall | Run D2 mAP50 | Run D2 mAP50-95 |
|---|---|---|---|---|---|
| longitudinal_crack | 0.406 | 0.476 | 0.369 | 0.384 | 0.177 |
| transverse_crack (8 boxes) | 0.050 | 1.000 | 0.000 | 0.068 | 0.022 |
| alligator_crack | 0.589 | 0.617 | 0.553 | 0.594 | 0.277 |
| pothole | 0.436 | 0.515 | 0.405 | 0.412 | 0.166 |
| **all** | **0.370** | 0.652 | 0.332 | **0.365** | 0.161 (B: 0.166) |

(Transverse precision 1.000 with recall 0.000 means the model made no transverse predictions that counted;
with 8 boxes this class says nothing.)

### Findings (Run D2)
1. **Clean, enough in-domain data works.** BharatPotHole mAP50 went from 0.028 (Run B) to 0.206 on the same
   leak-free test, about 7× higher. Recall rose from 0.098 to 0.252: it now finds about 1 in 4 potholes instead
   of 1 in 10. Still far from good, but a real change.
2. **Almost no forgetting.** India test mAP50 0.365 vs Run B 0.370 (−0.005); Run D had lost 0.024. Mixing an
   equal number of India images kept the cracks. Alligator even rose slightly (0.589 → 0.594); longitudinal
   (−0.022) and pothole (−0.024) dropped a little.
3. **Data mattered more than settings.** D and D2 used identical training settings; only the BharatPotHole data
   changed (395 leaky-filtered frames vs 5,161 video-split frames). D reached 0.068, D2 0.206.
4. **The D2 test is not the same as the Run C / Run D test**, so 0.206 must not be compared with Run D's 0.068
   directly; the fair comparison is Run B vs D2 on the same new test (0.028 → 0.206).
5. **Not checked yet:** the all-country RDD2022 test, and the pothole-videos clips. Both are needed before
   replacing `models/best.pt` (Run B) with D2.

### Video test: Run B vs Run D2 on the pothole-videos clips (CPU, every 5th frame)

| clip | model | frames with a box (conf 0.35) | boxes (conf 0.35) | score (0.35) | frames with a box (0.15) | score (0.15) |
|---|---|---|---|---|---|---|
| city dashcam (105 checked) | B | 23 | 23 (17 alligator, 5 longitudinal, 1 pothole) | 98.7 | 40 | 97.8 |
| | **D2** | 18 | 18 (10 alligator, 6 longitudinal, 2 pothole) | 99.1 | 36 | 98.2 |
| camera beside the wheel (122 checked) | B | 1 | 1 pothole | 99.9 | 4 | 99.1 |
| | **D2** | 5 | 5 pothole | 99.7 | 16 | 99.4 |
| rural road, water-filled potholes (41 checked) | B | 1 | 1 pothole | 99.8 Good | 18 | 95.9 Good |
| | **D2** | **41** | **209 pothole** | **84.6 Good** | 41 (607 boxes) | **66.7 Fair** |

![Run B vs Run D2, same rural frame](../docs/screenshots/video_rural_B_vs_D2.jpg)

- **The rural road failure is largely fixed.** Run B found 1 pothole box in 41 checked frames; D2 finds potholes
  in **every** checked frame (209 boxes). On the frame above, all 6 D2 boxes are real water-filled potholes and
  Run B has none. Many dry and far potholes are still missed.
- **The score is still too kind.** 84.6 is still "Good" at conf 0.35 for a plainly wrecked road; at 0.15 it
  becomes 66.7 "Fair". The score only counts box area, and boxes cover a small part of the frame. Picking the
  threshold properly (on validation, SPEC Phase 8) and the "uncertain" warning are still to do.
- **Slightly fewer crack boxes** on the city clip (alligator 17 → 10). No crack labels exist for these clips, so
  whether those were real cracks is not known; the India test (alligator mAP50 0.589 → 0.594) says crack
  detection did not get worse on labelled data.
- Not checked for D2: the all-country RDD2022 test (Run B 0.571). D2 was only tested on India + BharatPotHole.

### Test: all countries of RDD2022 `val/` (5,757 images, 8,327 boxes): Run B vs Run D2
Kaggle notebook `potholespotter-d2-all-country-test` (evaluation only, scripts from commit `808c111`, 432.9 s).
Run B was measured again in the same notebook and reproduced its earlier numbers exactly (0.571).

| class | Run B mAP50 | Run D2 precision | Run D2 recall | Run D2 mAP50 | Run D2 mAP50-95 |
|---|---|---|---|---|---|
| longitudinal_crack | 0.558 | 0.575 | 0.469 | 0.480 | 0.254 |
| transverse_crack | 0.580 | 0.640 | 0.360 | 0.440 | 0.214 |
| alligator_crack | 0.679 | 0.656 | 0.563 | 0.609 | 0.306 |
| pothole | 0.466 | 0.361 | 0.434 | 0.341 | 0.144 |
| **all** | **0.571** | 0.558 | 0.456 | **0.467** | 0.229 (B: 0.294) |

- **D2 forgot a lot outside India.** All-country mAP50 fell from 0.571 to 0.467 (−0.104), on every class.
  Transverse cracks (−0.140) and potholes (−0.125) dropped most. On the India test it barely moved (−0.005),
  because the 5,161 replay images were all Indian: the model kept what it was reminded of and lost the rest.
- So **D2 is an India specialist, Run B is the generalist.** D2: BharatPotHole 0.206 (B 0.028), India 0.365
  (B 0.370), rural video fixed. Run B: all countries 0.571 (D2 0.467).
- Fix to try next (one change): replay images from **all** countries instead of India only, so nothing is
  "unreminded". This is the standard answer to catastrophic forgetting (rehearsal / replay).

## Run D3: replay images from all countries (Phase 8)

Kaggle notebook `potholespotter-run-d3-all-country-replay`, GPU Tesla T4. Scripts from commit `6666352`.
Total run 3597.1 s, of which training 0.480 h (19 epochs, stopped early; best epoch 11).
Numbers copied from the Kaggle log; plots and `metrics/` files are not in the repo yet.

One change from D2: the 5,161 replay images are sampled from all countries' training images (29,365) instead of
India only. India is 20% of that pool (5,861 images), so only about 1 in 5 replay images is Indian.

| setting | value |
|---|---|
| start weights | Run B `best.pt` (not D2) |
| optimizer / lr0 | SGD / 0.001 |
| epochs / patience | 30 / 8 (stopped after 19; best epoch 11) |
| imgsz / batch / seed | 640 / 32 / 42 |
| train | 5,161 BharatPotHole frames (113 videos) + 5,161 RDD2022 train images from all countries |
| val | same as D2: 771 BharatPotHole frames + 641 RDD2022 India val images |
| test videos shared with train / val | 0 |

### All three tests, mAP50: Run B vs D2 vs D3

| test | Run B | Run D2 | Run D3 | D3 precision | D3 recall | D3 mAP50-95 |
|---|---|---|---|---|---|---|
| BharatPotHole, by video (1,142 images) | 0.028 | **0.206** | 0.185 | 0.353 | 0.198 | 0.066 |
| India RDD2022 (1,204 images) | **0.370** | 0.365 | 0.332 | 0.376 | 0.322 | 0.144 |
| All countries RDD2022 (5,757 images) | **0.571** | 0.467 | 0.532 | 0.596 | 0.506 | 0.266 |

### Per class, mAP50

| class | India: B | India: D2 | India: D3 | All: B | All: D2 | All: D3 |
|---|---|---|---|---|---|---|
| longitudinal_crack | 0.406 | 0.384 | 0.350 | 0.558 | 0.480 | 0.538 |
| transverse_crack (8 boxes in India) | 0.050 | 0.068 | 0.046 | 0.580 | 0.440 | 0.550 |
| alligator_crack | 0.589 | 0.594 | 0.558 | 0.679 | 0.609 | 0.642 |
| pothole | 0.436 | 0.412 | 0.376 | 0.466 | 0.341 | 0.397 |

### Findings (Run D3)
1. **It forgot less outside India.** All-country mAP50 is 0.532 vs D2's 0.467, on every class. It is still below
   Run B (0.571), so forgetting was reduced, not removed.
2. **It paid for that on Indian roads.** Both Indian tests are worse than D2: BharatPotHole 0.206 → 0.185 and India
   0.365 → 0.332. The model keeps what it is reminded of, and D3 was shown far fewer Indian replay images.
3. **No run wins everywhere.** B is best on all countries, D2 on Indian dashcam roads, D3 sits in between.
4. **Limits.** One seed per run, so small gaps could partly be luck. The validation set has no non-Indian RDD2022
   images, so the best epoch was picked without looking at other countries.

## Run E: image size 960 (Phase 8)

Kaggle notebook `potholespotter-run-e-image-size-960`, GPU Tesla T4, 2026-12-22. Total run 8090.3 s, of which training
1.692 h (27 epochs, stopped early; best epoch 19). Numbers copied from the Kaggle log.

One change from D2: images are 960 pixels wide instead of 640, for training and testing. Batch size went from 32 to 16
because bigger images need more GPU memory. All else is as in D2, including the India replay images.

| test (mAP50) | Run B | Run D2 | Run E | E precision | E recall | E mAP50-95 |
|---|---|---|---|---|---|---|
| BharatPotHole, by video (1,142 images) | 0.028 | 0.206 | **0.222** | 0.364 | 0.270 | 0.078 |
| India RDD2022 (1,204 images) | 0.370 | 0.365 | **0.385** | 0.398 | 0.387 | 0.178 |
| All countries RDD2022 (5,757 images) | **0.571** | 0.467 | 0.443 | 0.523 | 0.442 | 0.202 |

| class (mAP50) | India: D2 | India: E | All: D2 | All: E |
|---|---|---|---|---|
| longitudinal_crack | 0.384 | 0.365 | 0.480 | 0.478 |
| transverse_crack (8 boxes in India) | 0.068 | 0.195 | 0.440 | 0.412 |
| alligator_crack | 0.594 | 0.584 | 0.609 | 0.570 |
| pothole | 0.412 | 0.397 | 0.341 | 0.312 |

### Findings (Run E)
1. **A small gain on BharatPotHole** (0.206 → 0.222). Those images are 640×640, so 960 only enlarges them.
2. **The India gain is not real evidence.** The average rose from 0.365 to 0.385 only because transverse cracks jumped
   from 0.068 to 0.195, and that class has just 8 test boxes. The other three classes are slightly lower than in D2.
3. **It forgot a little more** outside India (0.467 → 0.443).
4. **It costs time:** about 1.7 to 2 times as long per image on the laptop CPU (see "CPU speed" below).
5. Its own best confidence threshold, picked on validation, is 0.171 (F1 0.378).

## Run F1: wet potholes added to training (Phase 8)

Kaggle notebook `potholespotter-run-f1-wet-potholes`, GPU Tesla T4, 2026-12-22. Total run 4609.3 s, of which training
0.716 h (23 epochs, stopped early; best epoch 15). Numbers copied from the Kaggle log.

One change from D2: 2,929 MWPD pothole images are added to the training images. Image size is 640, as in D2, so
compare F1 with D2 and not with E.

| test (mAP50) | Run B | Run D2 | Run F1 | F1 precision | F1 recall | F1 mAP50-95 |
|---|---|---|---|---|---|---|
| BharatPotHole, by video (1,142 images) | 0.028 | 0.206 | **0.222** | 0.356 | 0.241 | 0.074 |
| India RDD2022 (1,204 images) | 0.370 | 0.365 | **0.371** | 0.642 | 0.337 | 0.159 |
| All countries RDD2022 (5,757 images) | **0.571** | 0.467 | 0.321 | 0.501 | 0.337 | 0.145 |

| class (mAP50) | India: D2 | India: F1 | All: D2 | All: F1 |
|---|---|---|---|---|
| longitudinal_crack | 0.384 | 0.389 | 0.480 | 0.403 |
| transverse_crack (8 boxes in India) | 0.068 | 0.086 | 0.440 | 0.316 |
| alligator_crack | 0.594 | 0.594 | 0.609 | 0.285 |
| pothole | 0.412 | 0.415 | 0.341 | 0.281 |

### Findings (Run F1)
1. **A small gain on BharatPotHole** (0.206 → 0.222), the same score as Run E but at image size 640. India is unchanged.
2. **It forgot far more outside India** (0.467 → 0.321). Alligator cracks fell most (0.609 → 0.285). A likely reason,
   not tested: the new images only have pothole labels, so any crack in them teaches the model "nothing here".
3. **We have no wet-pothole test set**, so these tests can't show whether it finds water-filled potholes better. Only
   the rural video can hint at it.
4. Its own best confidence threshold, picked on validation, is 0.206 (F1 0.335).

### Which setup does Run F2 build on? Run E
- E and F1 tie on BharatPotHole, and E is far better on all countries (0.443 vs 0.321).
- Validation said the opposite: mAP50 0.313 for E and 0.330 for F1. It has only BharatPotHole and Indian images, so it
  can't see the forgetting.
- This comparison left out D2. See "Which fine-tuned model is best?" below.

## Run F2: stronger augmentation (Phase 8)

Kaggle notebook `potholespotter-run-f2-augmentation`, GPU Tesla T4, 2026-12-22. Scripts from commit `7fe4350`. Total run
6357.6 s, of which training 1.261 h (22 epochs, stopped early; best epoch 14). Numbers copied from the Kaggle log.

One change from E: training images are varied more (hsv_v 0.4 → 0.5, hsv_s 0.7 → 0.6, degrees 0 → 5, scale 0.5 → 0.6).

| test (mAP50) | Run D2 | Run E | Run F2 | F2 precision | F2 recall | F2 mAP50-95 |
|---|---|---|---|---|---|---|
| BharatPotHole, by video (1,142 images) | 0.206 | **0.222** | 0.181 | 0.312 | 0.212 | 0.059 |
| India RDD2022 (1,204 images) | 0.365 | **0.385** | 0.341 | 0.307 | 0.372 | 0.140 |
| All countries RDD2022 (5,757 images) | **0.467** | 0.443 | 0.423 | 0.518 | 0.423 | 0.185 |

| class (mAP50) | India: E | India: F2 | All: E | All: F2 |
|---|---|---|---|---|
| longitudinal_crack | 0.365 | 0.369 | 0.478 | 0.477 |
| transverse_crack (8 boxes in India) | 0.195 | 0.088 | 0.412 | 0.365 |
| alligator_crack | 0.584 | 0.516 | 0.570 | 0.544 |
| pothole | 0.397 | 0.390 | 0.312 | 0.304 |

### Findings (Run F2)
1. **Stronger augmentation made it worse** than E on all three tests. A failed experiment, recorded as it is.
2. Why is not tested. Four settings changed together, so we can't say which one hurt.
3. Its own best confidence threshold, picked on validation, is 0.132 (F1 0.343).

## Which fine-tuned model is best? Run D2 (Phase 8)

All four runs below used the same 1,412 validation images (771 BharatPotHole + 641 India), so they compare directly.

| run | what changed | val mAP50 | val mAP50-95 | BharatPotHole | India | All countries | laptop CPU time |
|---|---|---|---|---|---|---|---|
| **D2** | India replay, 640 | 0.325 | **0.145** | 0.206 | 0.365 | **0.467** | 1x |
| E | D2 + image size 960 | 0.313 | 0.138 | **0.222** | **0.385** | 0.443 | 1.7 to 2x |
| F1 | D2 + wet potholes | **0.330** | 0.144 | **0.222** | 0.371 | 0.321 | 1x |
| F2 | E + stronger augmentation | 0.308 | 0.132 | 0.181 | 0.341 | 0.423 | 1.7 to 2x |

(BharatPotHole, India and All countries are test mAP50. D3 used the same validation images, but its validation score was not
copied. It is below D2 on both Indian tests.)

- **Validation, which is what should pick a model, puts D2 and F1 level** and E and F2 lower.
- **D2 beats F1** because it forgets far less outside India (0.467 vs 0.321).
- **E's test gains are too small to trust:** +0.016 on BharatPotHole with one seed, and an India gain that comes from a
  class with 8 boxes. It also costs about twice the CPU time.
- **Correction:** F2 was built on E because we compared only E and F1. D2's validation score had been left out of that
  comparison. With it, the base would have been D2.
- So **bigger images, wet potholes and stronger augmentation did not clearly improve on D2.** The big step was D2
  itself: clean video-split data from the target domain (0.028 → 0.206).
- Run B is still the best model for roads in other countries (0.571).

## Confidence threshold: picked on validation (Phase 8)

Until now every result used confidence 0.35, a default nobody had tuned. The rule is now: use the confidence where
the mean F1 over the 4 classes is highest on the model's own **validation** images. The test sets are not used.

| model | validation images | best confidence | F1 there | source |
|---|---|---|---|---|
| **Run B** (`models/run_b_all_countries.pt`) | 3,263 (all countries) | **0.243** | 0.57 | `results/B_all_yolo26n/BoxF1_curve.png` |
| **Run D2** (`models/best.pt`) | 1,412 (771 BharatPotHole + 641 India) | **0.227** | 0.34 | `results/D2_videosplit_bharat/BoxF1_curve.png` |

- The numbers are read from the legends of the curves Ultralytics saved when it validated each `best.pt` after
  training. No new Kaggle run was needed. `DEFAULT_CONFIDENCE` is now 0.227, because Run D2
  is the shipped model (it was 0.243 while Run B was).
- Both peaks are well below 0.35, so the old default was hiding correct boxes.
- The hill is flat near the top, so 0.243 is not a magic number: nearby values give almost the same F1.
- The validation images also picked the best epoch, so their F1 is slightly optimistic. The threshold is still not
  tuned on test data.
- **It does not fix domain shift.** Run B's validation images are RDD2022 photos, so 0.243 is right for that kind of
  photo, not proven for dashcam video.
- mAP does not change, because it already averages over all confidences.
- All video tables above used 0.35 and 0.15. The re-run at 0.243 is below.

### The 3 videos at the new threshold (Run B, CPU, every 5th frame, 2026-12-22)

| clip | frames checked | frames with a box: 0.35 → 0.243 | boxes: 0.35 → 0.243 | score: 0.35 → 0.243 | "Uncertain" at 0.243? |
|---|---|---|---|---|---|
| city dashcam | 105 | 23 → 32 | 23 → 33 (20 alligator, 11 longitudinal, 2 pothole) | 98.7 → 98.3 Good | no |
| camera beside the wheel | 122 | 1 → 2 | 1 → 2 pothole | 99.9 → 99.6 Good | no |
| rural road, water-filled potholes | 41 | 1 → 8 | 1 → 10 pothole | 99.8 → 98.5 Good | **yes** (15 of 41 frames) |

- The 0.35 runs gave exactly the numbers recorded earlier, so the two columns compare fairly.
- **A better threshold does not rescue Run B on the rural road.** It finds 10 pothole boxes instead of 1, but the
  score is still 98.5 "Good" for a wrecked road. That needs a better model (Run D2 found 209 boxes at 0.35).
- **The warning does its job there:** the "Good" on the rural road now comes with "Uncertain".
- The warning limits were fixed before this run and not adjusted afterwards.

### The 3 videos with the shipped model (Run D2 at 0.227, CPU, every 5th frame, 2026-12-22)

| clip | frames checked | frames with a box: 0.35 → 0.227 | boxes: 0.35 → 0.227 | score: 0.35 → 0.227 | "Uncertain" at 0.227? |
|---|---|---|---|---|---|
| city dashcam | 105 | 18 → 29 | 18 → 29 (16 alligator, 9 longitudinal, 4 pothole) | 99.1 → 98.4 Good | no |
| camera beside the wheel | 122 | 5 → 10 | 5 → 11 pothole | 99.7 → 99.6 Good | no |
| rural road, water-filled potholes | 41 | 41 → 41 | 209 → 404 pothole | 84.6 Good → **75.2 Fair** | **yes** (40 of 41 frames) |

- The 0.35 runs gave exactly the numbers recorded in the Run D2 section, so the weights are the right ones.
- **The rural road is no longer "Good"**: 99.8 with Run B at 0.35, now 75.2 "Fair" with a warning.
- **It is still not "Poor", as it should be.** The score counts box area, and boxes cover a small part of the frame. We
  did not change the score formula to get a nicer result on this one clip.
- In 4 rural frames looked at by eye, the boxes sit on real potholes or puddles, but some overlap, so damage is partly
  counted twice. The clips have no labels, so precision was not measured.

### Shipped model
`models/best.pt` is now **Run D2**, because the project targets Indian roads and dashcams. Run B is kept as
`models/run_b_all_countries.pt`: it is better outside India (all-country mAP50 0.571 vs 0.467).
Tables above that say `models/best.pt` for Run B were written before this change.

For a new model: `python scripts/pick_threshold.py --weights best.pt --data <its data yaml> --name <run>`. It stops
if any validation image is also a test image.

## CPU speed: image size 640 vs 960 (2026-12-22)

Measured on the laptop with Run B's `models/best.pt`. Speed depends on the network and the image size, not on the
trained weights, so this also holds for the fine-tuned models. Same method as Run B's speed test: 10 sample images
× 5 passes after a warm-up. Two runs, with the two sizes alternating.

| image size | inference, median (max) | end to end, median (max) |
|---|---|---|
| 640, run 1 | 50.1 ms (58.1) | 52.4 ms (62.3) |
| 640, run 2 | 41.0 ms (53.4) | 43.3 ms (54.9) |
| 960, run 1 | 87.3 ms (98.8) | 95.0 ms (107.4) |
| 960, run 2 | 83.0 ms (104.7) | 89.6 ms (112.9) |

- **960 takes about 1.7 to 2 times as long as 640.** It has 2.25 times as many pixels.
- Both are far below the target of 1 s per image (SPEC NFR-1).
- Setup: Intel Core i7-1360P, plugged in, 12 torch threads, torch 2.15.0+cpu, Ultralytics 8.4.233, Python 3.11.9.
