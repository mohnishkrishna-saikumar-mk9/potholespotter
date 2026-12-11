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
Model: YOLO26 nano (2.5 M parameters), 50 epochs, imgsz 640, seed 42, one Tesla T4 on Kaggle (3.77 h).
Full details are in [results/experiments.md](results/experiments.md).

| Run | Train on | Test on | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| A | India only | India test (1,204 imgs) | *pending* | | | |
| B | All countries (29,365 imgs) | India test (1,204 imgs) | **0.370** | 0.166 | 0.416 | 0.343 |
| B | All countries | All-country test (5,757 imgs) | **0.571** | 0.294 | 0.643 | 0.521 |
| C | Best of A/B | BharatPotHole test | *pending* | | | |

Per class, Run B on India test (mAP50): longitudinal 0.406 · transverse 0.050 (only 8 examples, unreliable) ·
alligator 0.589 · pothole 0.436.

**Speed:** 4.6 ms/image on a T4 GPU; **51.5 ms/image** (median) on a laptop CPU (Intel i7-1360P).
End to end, including loading and resizing, it is 58.1 ms.

### Findings so far
1. Indian roads are harder: mAP50 0.370 on India vs 0.571 on all countries. Only 6,502 of the 32,628
   training images are Indian.
2. The model misses most potholes: recall is 0.409 on India, so it finds about 4 in 10. When it does flag
   one, it's right 54% of the time.
3. Alligator cracks are the easiest class everywhere (0.589 India, 0.679 all-country).
4. Training was close to its limit: val mAP50 moved only 0.573 → 0.579 over the last 8 epochs, and validation
   loss started rising slightly after epoch 45 (mild overfitting).
5. Domain shift shows up in testing: the model found nothing (even at confidence 0.05) on 5 BharatPotHole
   dashcam frames. Run C will measure this on the full test set.

### Failure examples
*Pending (Phase 3): 20 missed detections and false alarms, grouped by reason (shadow, wet road, blur,
road markings, small or far damage).*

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
# put best.pt in models/ (see models/README.md)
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
