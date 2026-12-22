# How PotholeSpotter works

The details behind the [README](../README.md): the pipeline, the health score, the Kaggle notebooks and using the
model from Python. For results see [results/experiments.md](../results/experiments.md).

## The 4 damage classes

| id | class | RDD2022 code | weight in the score |
|---|---|---|---|
| 0 | longitudinal crack (along the road) | D00 | 1 |
| 1 | transverse crack (across the road) | D10 | 1 |
| 2 | alligator crack (web of cracks) | D20 | 2 |
| 3 | pothole | D40 | 3 |

## The pipeline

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

## Example output

`python -m src.video` on the rural demo clip prints:
```
41 frames checked (every 5th of 202), 41 with at least one box
detections per class (same damage seen in several frames counts each time): {'longitudinal_crack': 0, 'transverse_crack': 0, 'alligator_crack': 0, 'pothole': 404}
Road health score (average over checked frames): 75.2 (Fair)
WARNING - Uncertain: possible damage the model isn't sure about (weak detections in 40 of 41 checked frames).
```

## Use it from Python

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

## Retrain it on Kaggle

Training and evaluation run in Kaggle notebooks (free T4 GPU); the datasets stay on Kaggle and are never downloaded.
Each notebook has **one config cell at the top** (model, epochs, image size, seed), writes the project scripts to
disk with `%%writefile`, runs them, and zips the outputs for download.

| notebook | what it does | Kaggle inputs | output |
|---|---|---|---|
| [`notebooks/01_profile_kaggle.ipynb`](../notebooks/01_profile_kaggle.ipynb) | Phase 1: profile the 3 datasets (label format, class counts, sizes, sample images) | RDD2022 YOLO, BharatPotHole, pothole-videos | profile reports + sample images (`docs/samples/`) |
| [`notebooks/train_kaggle.ipynb`](../notebooks/train_kaggle.ipynb) | Phase 2: **Run B**: train on all countries, evaluate on India + all-country test | RDD2022 YOLO | `best.pt`, `results.csv`, plots, metric tables (`results/B_all_yolo26n/`) |
| [`notebooks/phase3_kaggle.ipynb`](../notebooks/phase3_kaggle.ipynb) | Phase 3: **Run A** (India only), **Run C** (BharatPotHole test), 20 failure cases | RDD2022 YOLO, BharatPotHole, Run B notebook output | `results/A_india_yolo26n/`, Run C tables, `results/failures/` |
| [`notebooks/02_profile_mwpd_kaggle.ipynb`](../notebooks/02_profile_mwpd_kaggle.ipynb) | Phase 8: profile the wet-pothole dataset for Run F and check it for images from our test sets | MWPD + RDD India/Japan, RDD2022 YOLO, BharatPotHole | log + 3 contact sheets |
| [`notebooks/run_d_kaggle.ipynb`](../notebooks/run_d_kaggle.ipynb) | Phase 8: fine-tune Run B on BharatPotHole + replay images from RDD2022, with a video-leakage check. Last set to **Run F2** (Run E + stronger augmentation) | RDD2022 YOLO, BharatPotHole, Run B notebook output | `export_F2_augmentation.zip` |

**Run one yourself:** on kaggle.com, *Create → New Notebook → File → Import Notebook*, upload the `.ipynb`,
attach the inputs above (*Add Input*), turn on **GPU T4** and **Internet** (*Settings*), edit the config cell,
then **Save Version → Save & Run All**. Run B takes about 4.3 h, Run A + C about 1.2 h. Download the zip from the
*Output* tab.

The notebooks are generated from the scripts by `scripts/build_*_notebook.py`, so the code in the notebooks is the
same code that is tested locally.

Datasets: [RDD2022 YOLO](https://www.kaggle.com/datasets/sreekaraditya/rdd2022-yolo-crackscan-v2) ·
[BharatPotHole](https://www.kaggle.com/datasets/surbhisaswatimohanty/bharatpothole) ·
[pothole-videos](https://www.kaggle.com/datasets/arnavsan7x24/pothole-videos)

## Project layout

```
src/          detector, video, scoring, report, config   (the model code, unit-tested)
scripts/      profiling, label conversion, splits, training runner, evaluation, failure finder, notebook builders
notebooks/    the Kaggle notebooks
models/       best.pt (Run D2, default) and run_b_all_countries.pt (Run B), 5.5 MB each
results/      experiments.md, one folder per run (curves, confusion matrices, metric tables), failures/
docs/         LEARNING_NOTES.md (plain-English notes + interview Q&A per phase), samples/, screenshots/
tests/        pytest
```
