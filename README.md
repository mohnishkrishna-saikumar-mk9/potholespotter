# 🛣️ PotholeSpotter

Find potholes and road cracks in photos and dashcam video, and get a 0–100 road health score.
A YOLO object detector fine-tuned on 29k road images, served in a Streamlit app that runs on a laptop CPU.

> **Status:** model trained (Run B) and app working locally. Still to do: Run A / Run C experiments,
> failure analysis, live deployment and the demo GIF. All numbers below are real and come from the logs.

![Detection example](docs/screenshots/cli_detect_example.jpg)
*Model output on an RDD2022 photo (coloured boxes with labels). The thin red boxes with
`0:longitudinal` / `1:Tr…` are the human labels, drawn earlier when I profiled the dataset.*

## What it does
- **Detect – Image:** upload a photo and get boxes for 4 damage types, a count table, a road health score
  and a CSV report.
- **Detect – Video:** upload a clip of up to 60 s. The model checks every Nth frame. You get an annotated
  video, damage over time, an average score and a CSV report.
- **Results / About:** experiment tables, training curves, confusion matrix, how the score works.

| id | class | RDD2022 code |
|---|---|---|
| 0 | longitudinal crack | D00 |
| 1 | transverse crack | D10 |
| 2 | alligator crack | D20 |
| 3 | pothole | D40 |

## Results
Model: YOLO26 nano (2.5 M parameters), 50 epochs, imgsz 640, seed 42, one Tesla T4 on Kaggle (Run B 3.769 h, Run A 0.712 h).
Full details are in [results/experiments.md](results/experiments.md).

| Run | Train on | Test on | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| A | India only (5,861 imgs) | India test (1,204 imgs) | **0.373** | 0.156 | 0.342 | 0.425 |
| A | India only | All-country test (5,757 imgs) | 0.138 | 0.055 | 0.266 | 0.182 |
| B | All countries (29,365 imgs) | India test (1,204 imgs) | **0.370** | 0.166 | 0.416 | 0.343 |
| B | All countries | All-country test (5,757 imgs) | **0.571** | 0.294 | 0.643 | 0.521 |
| C | Run A model | BharatPotHole test (662 imgs, potholes only) | 0.013 | 0.00566 | 0.128 | 0.0278 |
| C | Run B model | BharatPotHole test (662 imgs, potholes only) | 0.0248 | 0.00959 | 0.0486 | 0.0957 |

Per class, Run B on India test (mAP50): longitudinal 0.406 · transverse 0.050 (only 8 examples, unreliable) ·
alligator 0.589 · pothole 0.436.

**Speed:** 4.6 ms/image on a T4 GPU; **51.5 ms/image** (median) on a laptop CPU (Intel i7-1360P).
End to end, including loading and resizing, it is 58.1 ms.

### Findings
1. **Extra data from other countries did not help on Indian roads.** India-only (A) scores mAP50 0.373 and
   all-countries (B) scores 0.370 on the same India test, which is basically a tie. A finds more damage
   (recall 0.425 vs 0.343) but gives more false alarms (precision 0.342 vs 0.416).
2. **B is the better general model.** On the all-country test, A drops to 0.138 while B gets 0.571, so the app
   uses B (`models/best.pt`).
3. **Both models fail on a different Indian dataset** (BharatPotHole, mAP50 0.013 and 0.0248). Its dashcam
   frames show small, far-away, often water-filled potholes, unlike RDD2022's road-facing photos. Doing well on
   one test set doesn't mean the model works on any Indian road.
4. **Potholes are often missed**: B finds about 4 in 10 on the India test (recall 0.409). Alligator cracks are the
   easiest class (mAP50 0.589 India for B, 0.610 for A). Transverse cracks have only 8 India test examples, so
   their score is unreliable.
5. **Small data overfits sooner**: A's validation mAP50 peaked at epoch 35 (0.390) and its validation loss rose
   after epoch 40. B was still slowly improving at epoch 50.

### Failure examples
20 India test images where the Run A model did worst (10 most misses, 10 most false alarms), with a reason for
each from looking at the image. Images and details: [results/failures/](results/failures/README.md).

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

## App test on real videos (pothole-videos clips)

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

| Image page | Video page |
|---|---|
| ![image page](docs/screenshots/app_image_page.jpg) | ![video page](docs/screenshots/app_video_page.jpg) |

| Results page (failure gallery) | A clear miss: rural clip, 1 box on a road full of potholes |
|---|---|
| ![results page](docs/screenshots/app_results_page.jpg) | ![rural miss](docs/screenshots/video_miss_rural_road.jpg) |

The clips are stock footage (iStock watermark) shared in the Kaggle `pothole-videos` dataset; frames are shown
here only as test results.

## How the road health score works
Each box adds **weight × (box area ÷ image area)**. Weights are pothole 3, alligator 2, other cracks 1.
**score = max(0, 100 − 100 × total)**. For example, one pothole covering 10% of the picture costs 30 points.
80–100 is Good, 50–79 Fair, 0–49 Poor. For video, the score is the average over the processed frames.
The score inherits the detector's misses, so treat it as an indicator, not a survey.

## Run it locally (Windows, PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# models/best.pt is already in the repo (see models/README.md)
streamlit run app/streamlit_app.py
```
Command-line check on one image:
```powershell
python -m src.detector path\to\road.jpg --save out.jpg
```
Tests (no model or dataset needed): `python -m pytest -q`. 42 tests.

## Retrain on Kaggle
1. Upload `notebooks/train_kaggle.ipynb` to Kaggle (File → Import Notebook).
2. Add input: dataset `sreekaraditya/rdd2022-yolo-crackscan-v2`. Turn on GPU T4 and Internet.
3. Edit the config cell (model, epochs, imgsz, seed), then **Save Version → Save & Run All**.
4. Download `export_<run>.zip` from the Output tab. Put `best.pt` in `models/` and the metrics in `results/`.

Phase 3 (Run A, Run C, failure cases) is `notebooks/phase3_kaggle.ipynb`. It also needs BharatPotHole and the
Run B notebook output as inputs.

## Project layout
`src/` holds the core logic (detector, scoring, report, video) · `app/` the Streamlit UI · `scripts/` data prep,
evaluation and Kaggle runners · `notebooks/` the Kaggle notebooks · `results/` metrics and plots · `tests/` pytest ·
`docs/LEARNING_NOTES.md` plain-English notes and interview Q&A for every phase.

## Datasets and licences
- **RDD2022** (Arya et al., 47k images, 6 countries). YOLO version on Kaggle:
  `sreekaraditya/rdd2022-yolo-crackscan-v2`. CC BY-SA 4.0.
- **BharatPotHole**, Kaggle `surbhisaswatimohanty/bharatpothole`. Testing only.
- **pothole-videos**, Kaggle `arnavsan7x24/pothole-videos`. Demo clips.
- **Ultralytics YOLO** is AGPL-3.0, so this repo is open source under the same terms.

## What I learned
Transfer learning, reading loss curves and spotting overfitting, precision vs recall vs mAP, why test
data must come from the target domain (Indian roads), keeping model code separate from app code so it can
be unit-tested, and running GPU training on Kaggle without downloading 47k images. Details are in
[docs/LEARNING_NOTES.md](docs/LEARNING_NOTES.md).
