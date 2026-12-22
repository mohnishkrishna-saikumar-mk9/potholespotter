# 🛣️ PotholeSpotter: road-damage detection with YOLO

A YOLO26-nano object detector, fine-tuned on 29k road photos, that finds **potholes and 3 kinds of cracks** in
road images and dashcam video and turns them into a **0–100 road health score**. It is trained on Kaggle's free
GPU, tested on Indian roads, and every number below comes from the real run logs. Weak results are reported too.

![Model output on a road photo](docs/screenshots/cli_detect_example.jpg)
*Model output on an RDD2022 photo (coloured boxes = predictions). The thin red boxes with `0:longitudinal` /
`1:Tr…` are the human labels, drawn when the dataset was profiled.*

| id | class | RDD2022 code | weight in the score |
|---|---|---|---|
| 0 | longitudinal crack (along the road) | D00 | 1 |
| 1 | transverse crack (across the road) | D10 | 1 |
| 2 | alligator crack (web of cracks) | D20 | 2 |
| 3 | pothole | D40 | 3 |

---

## How the project works

```mermaid
flowchart LR
    A[RDD2022 + BharatPotHole<br/>on Kaggle] --> B[1. Profile<br/>profile_dataset.py]
    B --> C[2. Convert labels<br/>to 4 fixed classes]
    C --> D[3. Split<br/>make_india_split.py]
    D --> E[4. Train YOLO26n<br/>Kaggle T4 GPU]
    E --> F[5. Evaluate<br/>evaluate.py]
    F --> G[6. Failure analysis<br/>find_failures.py]
    E --> H[models/best.pt]
    H --> I[7. Use the model<br/>src/detector.py · src/video.py]
    I --> J[Boxes + counts +<br/>health score + CSV]
```

1. **Profile every dataset first** (`scripts/profile_dataset.py`): count files, check the label format
   (box vs polygon), class IDs, image sizes, and draw sample labels. No guessing about the data.
2. **Map every dataset to 4 fixed classes** (above). BharatPotHole's single "pothole" class becomes class 3
   (`scripts/convert_bharatpothole.py`).
3. **Split** (`scripts/make_india_split.py`): RDD2022 `train/` → train + 10% validation (seed 42). RDD2022
   `val/` is held out as the **test set**, both for all countries and for India only (1,204 images).
4. **Train on Kaggle** (`scripts/kaggle_run.py`): images are shrunk once to 640 px on the fast local disk
   (`scripts/resize_copy.py`), then a COCO-pretrained `yolo26n.pt` is fine-tuned (transfer learning) for 50
   epochs at 640 px, batch 32, seed 42.
5. **Evaluate** (`scripts/evaluate.py`): precision, recall, mAP50 and mAP50-95 per class, on test sets the model
   never saw during training.
6. **Failure analysis** (`scripts/find_failures.py`): match each prediction to the labels (same class, IoU ≥ 0.5),
   save the 20 worst images, and group them by reason.
7. **Use the model** (`src/`): `detector.py` (one image), `video.py` (every Nth video frame, annotated output video),
   `scoring.py` (health score), `report.py` (CSV). This code is unit-tested without the real model (67 tests).

**Road health score:** each box adds *weight × box area ÷ image area*; **score = max(0, 100 − 100 × total)**.
For example, one pothole covering 10% of the picture costs 30 points. 80–100 Good, 50–79 Fair, 0–49 Poor. For video the score is the
average over the checked frames. It only counts what the model detects, so missed damage makes it too optimistic.

**Confidence threshold:** boxes below **0.227** are not counted. That is where F1 peaks for `models/best.pt` on its
validation images (never the test set); `scripts/pick_threshold.py` repeats the choice for a new model. If many boxes
fall between 0.15 and the threshold, the output adds a **"WARNING - Uncertain"** line, so a "Good" score is not
trusted blindly.

**Two models are included:** `models/best.pt` (**Run D2**, the default) for Indian roads and dashcams, and
`models/run_b_all_countries.pt` (**Run B**) for other countries, where it is clearly better (all-country mAP50 0.571 vs
0.467). Run B's own threshold is `--conf 0.243`.

---

## Kaggle code

Training and evaluation run in Kaggle notebooks (free T4 GPU); the datasets stay on Kaggle and are never downloaded.
Each notebook has **one config cell at the top** (model, epochs, image size, seed), writes the project scripts to
disk with `%%writefile`, runs them, and zips the outputs for download.

| notebook | what it does | Kaggle inputs | output |
|---|---|---|---|
| [`notebooks/01_profile_kaggle.ipynb`](notebooks/01_profile_kaggle.ipynb) | Phase 1: profile the 3 datasets (label format, class counts, sizes, sample images) | RDD2022 YOLO, BharatPotHole, pothole-videos | profile reports + sample images (`docs/samples/`) |
| [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) | Phase 2: **Run B**: train on all countries, evaluate on India + all-country test | RDD2022 YOLO | `best.pt`, `results.csv`, plots, metric tables (`results/B_all_yolo26n/`) |
| [`notebooks/phase3_kaggle.ipynb`](notebooks/phase3_kaggle.ipynb) | Phase 3: **Run A** (India only), **Run C** (BharatPotHole test), 20 failure cases | RDD2022 YOLO, BharatPotHole, Run B notebook output | `results/A_india_yolo26n/`, Run C tables, `results/failures/` |
| [`notebooks/02_profile_mwpd_kaggle.ipynb`](notebooks/02_profile_mwpd_kaggle.ipynb) | Phase 8: profile the wet-pothole dataset for Run F and check it for images from our test sets | MWPD + RDD India/Japan, RDD2022 YOLO, BharatPotHole | log + 3 contact sheets |
| [`notebooks/run_d_kaggle.ipynb`](notebooks/run_d_kaggle.ipynb) | Phase 8: fine-tune Run B on BharatPotHole + replay images from RDD2022, with a video-leakage check. Last set to **Run F2** (Run E + stronger augmentation) | RDD2022 YOLO, BharatPotHole, Run B notebook output | `export_F2_augmentation.zip` |

**Run one yourself:** on kaggle.com, *Create → New Notebook → File → Import Notebook*, upload the `.ipynb`,
attach the inputs above (*Add Input*), turn on **GPU T4** and **Internet** (*Settings*), edit the config cell,
then **Save Version → Save & Run All**. Run B takes about 4.3 h, Run A + C about 1.2 h. Download the zip from the
*Output* tab.

The notebooks are generated from the scripts by `scripts/build_*_notebook.py`, so the code in the notebooks is the
same code that is tested locally.

Datasets: [RDD2022 YOLO](https://www.kaggle.com/datasets/sreekaraditya/rdd2022-yolo-crackscan-v2) ·
[BharatPotHole](https://www.kaggle.com/datasets/surbhisaswatimohanty/bharatpothole) ·
[pothole-videos](https://www.kaggle.com/datasets/arnavsan7x24/pothole-videos)

---

## Results

YOLO26 nano (2.5 M parameters), 50 epochs, imgsz 640, batch 32, seed 42, one Tesla T4 (Run B 3.769 h, Run A 0.712 h).
Full write-up with every table: [results/experiments.md](results/experiments.md).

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

**Speed:** 4.6 ms/image on a T4 GPU; **51.5 ms/image** (median) on a laptop CPU (Intel i7-1360P), 58.1 ms end to end.

### What the results look like

**Training curves (Run B):** losses go down, validation mAP goes up and flattens near epoch 50.
![Run B training curves](results/B_all_yolo26n/results.png)

**Confusion matrix (Run B, normalised):** how often each true class is predicted as each class; the last
column/row is "background" (missed damage / false alarms).

<img src="results/B_all_yolo26n/confusion_matrix_normalized.png" width="600" alt="Run B confusion matrix">

**Human labels vs model predictions on Indian validation roads (Run A):**

| labels (ground truth) | model predictions |
|---|---|
| ![labels](results/A_india_yolo26n/val_batch0_labels.jpg) | ![predictions](results/A_india_yolo26n/val_batch0_pred.jpg) |

**Failure analysis:** the 20 India test images where the model did worst (10 most misses, 10 most false
alarms), each looked at and given a reason. Thick green = missed label, thick red = false alarm, thin boxes =
correct matches. All 20 images and the table are in [results/failures/](results/failures/README.md).

| found some, missed many (box grouping) | lane markings called cracks | pothole texture called alligator |
|---|---|---|
| ![](results/failures/failure_03_India_009856.jpg) | ![](results/failures/failure_16_India_008254.jpg) | ![](results/failures/failure_20_India_009171.jpg) |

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

**Video test (pothole-videos clips, Run B model, conf 0.35, every 5th frame, CPU):**

| clip | length | frames checked | frames with a box | frames with a box at conf 0.15 | video score |
|---|---|---|---|---|---|
| city dashcam | 21.9 s | 105 | 23 | 40 | 98.7 Good |
| camera low, beside the wheel | 24.3 s | 122 | 1 | 4 | 99.9 Good |
| rural road full of water-filled potholes | 8.1 s | 41 | 1 | 18 | 99.8 Good |

<img src="docs/screenshots/video_miss_rural_road.jpg" width="560" alt="Rural clip: one box on a road full of potholes">

*A clear miss: one pothole box on a badly damaged rural road. The clips are stock footage (iStock watermark) from
the Kaggle `pothole-videos` dataset, shown here only as test results.*

**After fine-tuning (Run D2)**, the same rural clip: potholes found in **41 of 41** checked frames (209 boxes,
Run B: 1), and every box on the frame below is a real water-filled pothole. The score is still too kind
(84.6 "Good" at conf 0.35, 66.7 "Fair" at 0.15), and dry or far potholes are still missed.

**With the shipped settings (Run D2, conf 0.227 picked on validation):**

| clip | frames with a box | boxes | video score | "Uncertain" warning |
|---|---|---|---|---|
| city dashcam | 29 of 105 | 29 (16 alligator, 9 longitudinal, 4 pothole) | 98.4 Good | no |
| camera beside the wheel | 10 of 122 | 11 pothole | 99.6 Good | no |
| rural road full of water-filled potholes | **41 of 41** | **404 pothole** | **75.2 Fair** | **yes** |

The rural road went from 99.8 "Good" to 75.2 "Fair" plus a warning. That is better but still too kind: the score
counts box area, and even a wrecked road is mostly not covered by boxes.

<img src="docs/screenshots/video_rural_B_vs_D2.jpg" width="560" alt="Same rural frame: Run B no boxes, Run D2 six pothole boxes">

### Findings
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
   [results/experiments.md](results/experiments.md#run-d-fine-tune-run-b-on-bharatpothole--india-rdd2022-phase-8).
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

---

## Use the model (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt          # CPU PyTorch + Ultralytics
```

One image: prints each detection and the health score, and saves the image with boxes:
```powershell
python -m src.detector path\to\road.jpg --save out.jpg
```

A video (≤ 60 s): checks every 5th frame and writes an annotated `.webm` plus an optional CSV:
```powershell
python -m src.video path\to\clip.mp4 --csv report.csv
```
Example output on the rural clip:
```
41 frames checked (every 5th of 202), 41 with at least one box
detections per class (same damage seen in several frames counts each time): {'longitudinal_crack': 0, 'transverse_crack': 0, 'alligator_crack': 0, 'pothole': 404}
Road health score (average over checked frames): 75.2 (Fair)
WARNING - Uncertain: possible damage the model isn't sure about (weak detections in 40 of 41 checked frames).
```

From Python:
```python
import cv2
from src.detector import load_model, detect, draw
from src.scoring import health_score

model = load_model("models/best.pt")
img = cv2.imread("road.jpg")
dets = detect(model, img)                     # list of Detection(class_id, confidence, box)
print([(d.class_name, round(d.confidence, 2)) for d in dets])
print(health_score(dets, img.shape[1], img.shape[0]))
cv2.imwrite("out.jpg", draw(img, dets))
```

Tests (no model or dataset needed): `python -m pytest -q` (67 tests).

---

## Project layout
```
src/          detector, video, scoring, report, config   (the model code, unit-tested)
scripts/      profiling, label conversion, splits, training runner, evaluation, failure finder, notebook builders
notebooks/    the 4 Kaggle notebooks
models/       best.pt (Run D2, default) and run_b_all_countries.pt (Run B), 5.5 MB each
results/      experiments.md, one folder per run (curves, confusion matrices, metric tables), failures/
docs/         LEARNING_NOTES.md (plain-English notes + interview Q&A per phase), samples/, screenshots/
tests/        pytest
```

## Datasets and licences
- **RDD2022** (Arya et al., 47k images, 6 countries). YOLO version on Kaggle:
  `sreekaraditya/rdd2022-yolo-crackscan-v2`. CC BY-SA 4.0.
- **BharatPotHole**, Kaggle `surbhisaswatimohanty/bharatpothole`. CC BY 4.0. Testing only for Runs A–C; also used for
  training in Phase 8, so the shipped `models/best.pt` (Run D2) learned from it. Run B never trained on it.
- **pothole-videos**, Kaggle `arnavsan7x24/pothole-videos`. Video test only.
- **Ultralytics YOLO** is AGPL-3.0, so this repo is open source under the same terms: see [LICENSE](LICENSE).

## What I learned
Transfer learning, reading loss curves and spotting overfitting, precision vs recall vs mAP, why test data must
come from the target domain, how IoU matching shapes the metric, and running GPU training on Kaggle without
downloading 47k images. Details are in [docs/LEARNING_NOTES.md](docs/LEARNING_NOTES.md).
