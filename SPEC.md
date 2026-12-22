# PotholeSpotter — Project Specification (SRS + Build Roadmap)

> **Single source of truth.** Claude Code: read this whole file and `CLAUDE.md` before writing code.
> Build **phase by phase** (Section 10), tick the checkboxes, and follow the learning rules in `CLAUDE.md`.

---

## 1. Overview

**PotholeSpotter** is a computer-vision app that finds road damage (potholes and 3 kinds of cracks) in
road photos and dashcam videos, counts it, and gives the road a **health score**.

It has two halves, and both matter equally:
1. **Model** — a YOLO object detector fine-tuned on real road-damage data, with measured accuracy and
   honest experiments (India-only vs multi-country training).
2. **UI** — a Streamlit web app where anyone can upload an image or video and see boxes, counts, a road
   health score, and download a report.

### 1.1 Why (portfolio goals)
Owner: B.Tech CS student targeting **Computer Vision / ML Robotics** and **MLOps / ML Platform** roles.
The project must prove, in ways the owner can explain in an interview:

| Skill | Evidence |
|---|---|
| Deep learning with PyTorch | Fine-tuned YOLO detector, training curves, chosen hyperparameters |
| Computer vision | Object detection, video frame processing, OpenCV drawing |
| Evaluation mindset | mAP per class, India vs multi-country experiment, failure analysis |
| Building a product | Streamlit app (image + video), health score, CSV report |
| Engineering basics | Clean `src/` package, tests, README with results, small commits |

### 1.2 Out of scope (for v1)
- Training on the owner's laptop (training runs in a **Kaggle notebook** with a free GPU)
- Pixel-level crack segmentation (possible later upgrade)
- ONNX / quantization / C++ (Phase 7, optional — the bridge to MLOps / edge roles)
- User accounts, databases

---

## 2. Classes

| ID | Name | RDD2022 code | Meaning |
|---|---|---|---|
| 0 | longitudinal_crack | D00 | Crack along the direction of the road |
| 1 | transverse_crack | D10 | Crack across the road |
| 2 | alligator_crack | D20 | Web-like cracks (looks like alligator skin) |
| 3 | pothole | D40 | Hole in the road surface |

Every dataset is mapped to these 4 IDs. A dataset that has only potholes is mapped to ID 3 and used
only for pothole training/evaluation.

---

## 3. Datasets (used directly on Kaggle — not downloaded)

> Datasets stay on Kaggle and are attached to Kaggle notebooks. Profiling runs in
> `notebooks/01_profile_kaggle.ipynb`; training in `notebooks/train_kaggle.ipynb`.

| Role | Dataset | Kaggle link | Notes |
|---|---|---|---|
| Main training | RDD2022 YOLO | kaggle.com/datasets/sreekaraditya/rdd2022-yolo-crackscan-v2 | 47,420 images, 4 classes, YOLO format, split train/val/test, CC BY-SA 4.0 |
| India subset | (filter of the above) | — | Indian images only, for the India experiment (see 5.2) |
| Indian potholes | BharatPotHole | kaggle.com/datasets/surbhisaswatimohanty/bharatpothole | Indian dashcam frames; YOLO format, 1 class (`pothole` = id 0 → **remap to 3**), some polygon labels → **convert to boxes** (see 3.1) |
| Test videos | pothole-videos | kaggle.com/datasets/arnavsan7x24/pothole-videos | City and rural pothole videos for the app demo |
| Own video (later) | Owner's phone/dashcam recording | — | Best demo: "tested on roads in my city" |

**Before using any dataset:** write `scripts/profile_dataset.py` that prints folder structure, number of
images and label files, class counts, image sizes, and 5 sample label lines; save a few sample images with
boxes drawn to `docs/samples/`. Update this section if anything differs from the table.

**How to tell which images are Indian in RDD2022:** check file names / folders (the original RDD2022 names
images by country, e.g. `India_000123.jpg`). If the Kaggle copy lost the country names, say so and ask the
owner before guessing.

Data stays out of git (`data/` is gitignored). The README credits every dataset and licence.

### 3.1 Profiling findings (2026-12-11, `notebooks/01_profile_kaggle.ipynb` on Kaggle)

**RDD2022 YOLO** (`/kaggle/input/datasets/sreekaraditya/rdd2022-yolo-crackscan-v2`)
- 47,420 images, one YOLO `.txt` per image. Splits: train 32,628 · val 5,757 · test 9,035.
- `data.yaml` names: `Longitudinal, Transverse, Alligator, Pothole` = IDs 0–3, which **matches Section 2 exactly**,
  so no remapping is needed.
- All label lines are 5-value boxes (55,006 boxes in total). There are no polygons and no coords outside 0–1.
- ⚠️ **The test split has no labels.** All 9,035 test label files are empty, as in the original RDD2022, whose
  test labels were never released. So we **cannot measure accuracy on `test/`**. Plan: use `val/` as our test set
  and split a new validation set out of `train/`.
- 23,653 label files are empty (no damage). That's the 9,035 test files plus 14,618 background images in train/val.
- **Country is in the file name** (`India_005776.jpg`), so the India split is possible. Images per country (all splits):
  Japan 13,133 · Norway 10,201 · **India 9,665** · United States 6,005 · China 4,878 (incl. `China_Drone`,
  `China_MotorBike`) · Czech 3,538.
- **Class imbalance** (boxes, train + val): longitudinal 26,016 (47%) · transverse 11,830 (22%) ·
  alligator 10,616 (19%) · **pothole 6,544 (12%, rarest)**. Train: 22,083 / 10,032 / 9,025 / 5,539.
  Val: 3,933 / 1,798 / 1,591 / 1,005.
- Image sizes vary: 600×600 is most common, plus 720×720, 640×640, 512×512, and large ~4040×2035 (Norway)
  photos. YOLO resizes everything to 640, so this is fine.

**BharatPotHole** (`/kaggle/input/datasets/surbhisaswatimohanty/bharatpothole/BharatPotHole/BharatPotHole`)
- Already YOLO format (a Roboflow export). 7,074 images, all 640×640. Splits: train 5,067 · valid 1,345 · test 662.
- 1 class, `pothole` = **ID 0, so it must be remapped to our ID 3**.
- 11,850 box lines (test 1,121 · train 8,519 · valid 2,210) **plus ~370 polygon lines** (9–145 values), which
  need converting to boxes (min/max of the points). 2,878 images have no potholes.
- Potholes are small (often ~2–6% of image width) and the frames come from dashcam videos, so neighbouring
  frames look almost the same. Never mix one video's frames across splits.
- Licence: `data.yaml` (Roboflow) says **CC BY 4.0**. Credit it in the README.

**Visual check** (`docs/samples/`, 5 images per dataset with ground-truth boxes): the boxes sit on real damage,
and the class IDs match the visible damage, so the labels look correct.
- RDD2022 United States images are Google Street View photos (watermarked), a different viewpoint from a dashcam.
  The India images show faded, dusty roads where potholes are hard to see.
- BharatPotHole: fisheye dashcam with windshield reflections, water-filled potholes and many tiny far-away
  boxes. The frames look horizontally squeezed into 640×640 (Roboflow "stretch" resize). This is a real
  domain shift from RDD2022, which makes Run C a fair test.

**MWPD + RDD India/Japan** (`badri467/mwpd-rdd-india-japan-dataset`, profiled 2026-12-22 with `scripts/profile_mwpd.py`)
- 15,164 images. **12,235 are RDD2022 images we already have**, renamed with the country twice
  (`India_India_000123.jpg`), and **1,851 of those are in our RDD2022 test set** (1,669 in its `train` folder). Training
  on the dataset as it comes would leak test images, so all RDD2022 images are left out.
- The other **2,929 images are MWPD** (names like `Japan_12_jpg.rf.<hash>.jpg`, although they are not from Japan's RDD
  images): all 640x640, 7,406 boxes, only class 3 (pothole), so no remapping. Every image has at least one box.
- None of them is the same picture as an RDD2022 test or BharatPotHole image (perceptual hash). 357 are near copies of
  another MWPD image, which is fine because they are only used for training.
- By eye (15 sample images with boxes drawn): boxes sit on real potholes, some wet. Many are close-ups, and some are rotated or turned grey by
  the dataset's author. That is a different view from a dashcam.
- Licence on Kaggle: MIT.

**pothole-videos** (`/kaggle/input/datasets/arnavsan7x24/pothole-videos`)
- 3 videos, no labels: `cityRoad_potHoles.mp4` (22 s), `cityRoad_potHoles-side.mp4` (24 s),
  `ruralRoad_potHoles.mp4` (8 s). All 640×360 at 24–25 fps, so all fit the app's 60 s limit.

---

## 4. Architecture

```
            TRAINING (Kaggle notebook, free GPU)                 APP (owner's laptop, CPU)
┌──────────────────────────────────────────────┐       ┌───────────────────────────────────────┐
│ datasets → profile → (convert) → data.yaml    │       │ Streamlit UI                          │
│   → YOLO fine-tune (Ultralytics, PyTorch)     │       │   upload image / video                │
│   → evaluate (mAP per class, India test set)  │  best.pt  → src/detector.py  (load model once) │
│   → export best.pt + results.csv + plots ─────┼──────▶│   → src/video.py     (every Nth frame) │
└──────────────────────────────────────────────┘       │   → src/scoring.py   (health score)    │
                                                       │   → src/report.py    (CSV report)      │
                                                       │   → boxes + counts + score + download  │
                                                       └───────────────────────────────────────┘
```

### 4.1 Tech stack
| Part | Choice | Why |
|---|---|---|
| Model | Ultralytics YOLO (nano or small), PyTorch | Standard real-time detector; fine-tuning takes ~10 lines |
| Training | Kaggle Notebook (GPU) | Free GPU; datasets attach without downloading |
| Image/video | OpenCV | Read frames, draw boxes |
| UI | Streamlit | Fast to build, free hosting |
| Tests | pytest | Owner learns testing |
| Hosting (Phase 6) | Hugging Face Spaces or Streamlit Community Cloud | Free live link for the resume |

Licence note: Ultralytics is AGPL-3.0 — fine for a public, open-source portfolio repo. Mention it in README.

### 4.2 Repository structure
```
pothole-spotter/
├── CLAUDE.md                 # rules for Claude Code
├── SPEC.md                   # this file
├── README.md                 # results, demo GIF, how to run
├── requirements.txt
├── .gitignore                # data/, runs/, *.pt (except models/README), .venv
├── data/                     # gitignored — datasets live here locally
├── notebooks/
│   └── train_kaggle.ipynb    # the training notebook the owner runs on Kaggle
├── scripts/
│   ├── profile_dataset.py
│   ├── convert_bharatpothole.py   # only if its format needs converting
│   ├── make_india_split.py
│   └── evaluate.py           # mAP on a chosen test set, saves results table
├── src/
│   ├── config.py             # class names, colours, thresholds, frame step
│   ├── detector.py           # load model once; detect(image) -> list of Detection
│   ├── video.py              # process video: every Nth frame, write annotated video
│   ├── scoring.py            # road health score from detections
│   └── report.py             # detections -> CSV / summary dict
├── app/
│   └── streamlit_app.py      # the UI (pages in Section 6)
├── models/
│   └── README.md             # where to put best.pt (weights not committed if > 50 MB)
├── results/                  # committed: metrics tables, training plots, failure examples
├── tests/
│   ├── test_scoring.py
│   ├── test_report.py
│   └── test_label_conversion.py
└── docs/
    ├── LEARNING_NOTES.md     # plain-English notes + interview Q&A, one section per phase
    ├── samples/
    └── screenshots/
```

---

## 5. Model

### 5.1 Training (in `notebooks/train_kaggle.ipynb`)
- Start from pretrained YOLO weights (**transfer learning**), nano first (fast), small if time allows.
- Image size 640, ~50 epochs to start; early stopping on.
- Keep every run's `results.csv`, confusion matrix and PR curves; copy the important ones to `results/`.
- The notebook must be readable top-to-bottom by the owner: a markdown cell before every code cell that
  explains what it does and why.

### 5.2 Experiments (the part that makes the project interesting)
| Run | Train on | Test on | Question it answers |
|---|---|---|---|
| A | India images only | India test images | How good is a model trained only on Indian roads? |
| B | All countries | India test images | Does extra data from other countries help Indian roads? |
| C | Best of A/B | BharatPotHole (pothole class only) | Does it work on different Indian dashcam footage? |

**Test sets (decided in Phase 1, see 3.1):** RDD2022 `test/` has no labels, so "India test images" = the India
images in the labelled `val/` split (`india_test.txt` from `scripts/make_india_split.py`). Training uses
`train/` split 90/10 (seed 42) into train/val; the India-only lists are subsets of that same split. Run C
uses BharatPotHole after `scripts/convert_bharatpothole.py` (pothole 0 → 3, polygons → boxes).

Report: **mAP@0.5 per class and overall**, precision, recall, and inference time per image (CPU) in
`results/experiments.md`. Write 3–5 sentences of findings in plain English.

### 5.3 Failure analysis
Save 20 wrong predictions (missed damage, false alarms) to `results/failures/`. Group them by reason
(shadow, wet road, blur, road markings, small/far damage) in a short table. Interviewers love this.

---

## 6. UI (Streamlit)

| Page | What the user sees |
|---|---|
| **Detect – Image** | Upload a photo → image with coloured boxes + label + confidence; count table per class; road health score with colour (green / amber / red) |
| **Detect – Video** | Upload a short video → progress bar → annotated video to play/download; damage count over time (line chart); total counts and score |
| **Results** | The experiment table (A/B/C), training curves, confusion matrix, 4–6 failure examples with reasons |
| **About** | What the project is, classes with example images, datasets + licences, how the score works, link to GitHub |

UI rules:
- Sidebar: confidence threshold slider (default 0.35) and video frame step (default every 5th frame).
- Load the model once (`st.cache_resource`).
- Limit video length (e.g. 60 s) and say so on the page; show a friendly message if a file is too big.
- A "Download report (CSV)" button: one row per detection (frame, class, confidence, box).

### 6.1 Road health score (`src/scoring.py`)
Simple and explainable — the owner must be able to defend it:
- Each detection adds `weight[class] × (box area / image area)`; weights: pothole 3, alligator 2,
  transverse 1, longitudinal 1.
- `score = max(0, 100 − scale × total_damage)`, with `scale` chosen so a frame full of potholes scores near 0.
- Bands: 80–100 Good, 50–79 Fair, 0–49 Poor.
- For video: average over processed frames.
- Document the formula on the About page. Unit-test it (empty road = 100, more/larger damage = lower).

---

## 7. Non-functional requirements
| ID | Requirement | Target |
|---|---|---|
| NFR-1 | Image inference on laptop CPU | < 1 s per image (nano model) |
| NFR-2 | 60-second video, every 5th frame, CPU | < 2 minutes |
| NFR-3 | Reproducible training | Notebook runs top-to-bottom on Kaggle; seed fixed; settings in one cell |
| NFR-4 | Repo hygiene | No datasets, `runs/` or large weights in git |
| NFR-5 | Code quality | Type hints, short docstrings, small functions, tests pass |

---

## 8. Testing
- `test_scoring.py`: empty detections → 100; one large pothole scores lower than one small crack; score never below 0.
- `test_report.py`: CSV has the right columns and one row per detection.
- `test_label_conversion.py`: a known box in VOC/other format converts to the exact expected YOLO line.
- Tests must not need the real model or datasets (use small fake detections).

---

## 9. README must include
Keep it short: one screen or two, plain English, for newcomers and recruiters (owner's decision, 2026-12-22).
One picture · what it does · small results table · 3–4 findings, including what doesn't work · how to run (Windows) ·
links to the details · datasets and licences.
Everything longer goes to `docs/HOW_IT_WORKS.md` (pipeline, score, Kaggle) or `results/experiments.md` (all numbers).

---

## 10. Build Roadmap (work in this order)

Each phase ends with: tests passing, `docs/LEARNING_NOTES.md` updated, a short summary to the owner,
and a suggested commit message. **Do not start the next phase until the owner says they understood this one.**

### Phase 0 — Setup
- [x] Folder structure, `.gitignore`, `requirements.txt`, empty `src/` modules with docstrings
- [x] `git init`, first commit
- [x] LEARNING_NOTES: what object detection is (vs classification), what YOLO is, what transfer learning is

### Phase 1 — Understand the data
- [x] `scripts/profile_dataset.py` run on each dataset; findings written into Section 3
- [x] Sample images with boxes drawn saved to `docs/samples/`
- [x] Decide India split and BharatPotHole conversion (if needed); write + test the conversion
- [x] LEARNING_NOTES: YOLO label format, class imbalance (which damage types are rare)

### Phase 2 — First model (baseline)
- [x] `notebooks/train_kaggle.ipynb` — explained cells; train Run B (all countries) with YOLO nano
- [x] Owner runs it on Kaggle and downloads `best.pt` + results into the repo
- [x] `scripts/evaluate.py`; first metrics in `results/experiments.md`
- [x] LEARNING_NOTES: epochs, loss curves, overfitting, mAP / precision / recall in simple words

### Phase 3 — Experiments + failure analysis
- [x] Runs A and C; full results table; 3–5 findings
- [x] 20 failure examples grouped by reason
- [x] LEARNING_NOTES: why cracks are harder than potholes; why domain (country) matters

### Phase 4 — Core logic (`src/`)
- [x] `detector.py`, `scoring.py`, `report.py`, `video.py` + tests
- [x] Command-line check: `python -m src.detector path/to/image.jpg` prints detections

### Phase 5 — UI (built and tested, later removed by the owner; see Phase 6)
- [x] Streamlit app with the 4 pages in Section 6
- [x] Tested with the pothole-videos clips; screenshots in `docs/screenshots/`

### Phase 6 — Ship it
> **Owner decision (2026-12-12): model-only repository, no UI and no live deployment.** The Streamlit app (Phase 5)
> was built and tested, then removed. Free hosting was also an obstacle: Hugging Face now requires PRO for
> Docker/Gradio Spaces. Instead the repo shows the Kaggle notebooks, how the pipeline works, and the results with images.
- [x] Public GitHub repo with model, Kaggle notebooks, results and README
- [x] README complete: how it works, Kaggle code, results with images, findings, usage (CLI + Python)
- [x] Command-line tools instead of the UI: `python -m src.detector` (image), `python -m src.video` (video)
- [ ] Record 1–2 minutes of the owner's own road video and run it through `src.video` (optional but strong)

### Phase 8 — Fix the failures (Runs D, E, F)
One change per run, every result in `results/experiments.md`, explain each step before coding.
Reusable runner: `scripts/kaggle_finetune.py` (settings in the notebook's config cell).
- [x] **Run D**: fine-tune Run B (`models/best.pt`) on BharatPotHole train + an equal number of RDD2022 India train
      images. SGD set explicitly (`optimizer=auto` ignores `lr0`), lr0 0.001 (10× lower than Run B), 30 epochs,
      patience 8, imgsz 640, seed 42. Before training: check BharatPotHole for **video leakage** (frames of one
      video in both train and test); drop leaking videos from train/valid, keep the test split unchanged.
      Evaluate on BharatPotHole test (vs Run C 0.0248) **and** RDD India test (vs 0.370) to check forgetting.
- [x] **Run D2**: Run D found BharatPotHole's official splits leak (89 of 93 test videos also in train). Pool all
      7,074 frames and re-split **by video** 70/15/15 (seed 42); val = Bharat val + the same number of India val
      images; measure Run B on the new test too (fair before/after). Same training settings as Run D.
- [x] **Run D3**: D2 forgot other countries (all-country mAP50 0.571 -> 0.467) because every replay image was
      Indian. Same as D2, but the 5,161 replay images come from ALL countries' training images. Tests: BharatPotHole
      video-split, India, all-country.
- [x] **Run E**: Run D2 + imgsz 960 (batch 16), on D2's data mix (owner's choice, 2026-12-22). Compare with D2 on all
      three tests; re-measure CPU speed. BharatPotHole is 640x640, so 960 enlarges it without adding detail.
      Result: BharatPotHole 0.206 -> 0.222, India 0.385, all-country 0.443; 1.7-2x the CPU time.
- [x] **Run F**, split into one change per run:
  - [x] **F1**: Run D2 + 2,929 MWPD pothole images (training only), imgsz 640.
        Result: BharatPotHole 0.222, India 0.371, but all-country only 0.321.
  - [x] **F2**: Run E + stronger augmentation (hsv_v 0.5, hsv_s 0.6, degrees 5, scale 0.6).
        Result: worse than E on all three tests (BharatPotHole 0.181, India 0.341, all-country 0.423).
  - **Best fine-tuned model: Run D2** (see results/experiments.md, "Which fine-tuned model is best?").
  - Hard negatives need no run: 4,881 of D2's 10,322 training images (47%) already have empty labels, far more than
    the planned 10%.
- [x] Pick the confidence threshold where F1 is highest on the **validation** set only: 0.243 for Run B,
      0.227 for Run D2. Repeat with `scripts/pick_threshold.py` for any new model.
- [x] Re-run the 3 videos with the picked threshold (done for Run B and Run D2).
- [x] Ship the winner: `models/best.pt` is now **Run D2**; Run B stays as `models/run_b_all_countries.pt`.
- [x] "Uncertain" warning in the score output when many detections fall between conf 0.15 and the threshold
      (image: 3 or more; video: in at least a quarter of the checked frames).
- [x] LEARNING_NOTES: fine-tuning, catastrophic forgetting, data leakage, picking a threshold without cheating.

### Phase 7 — Optional: make it fast (bridge to MLOps / edge roles)
- [ ] Export to ONNX; INT8 quantization; table of size / speed / accuracy (PyTorch vs ONNX vs INT8)
- [ ] Use the faster model in the app behind a toggle

---

## 11. Resume bullets
Every number comes from `results/experiments.md`. Update them if the shipped model changes.

> **PotholeSpotter – Road Damage Detection** · PyTorch, YOLO, OpenCV · [GitHub]
> - Fine-tuned a YOLO detector on 29K+ road images (RDD2022) to find potholes and 3 crack types; reached 37.0% mAP@0.5 on Indian roads and 57.1% on the all-country test (Run B).
> - Found that 89 of 93 test videos in a second Indian dataset (BharatPotHole) leaked into its training split; re-split it by video and fine-tuned, raising mAP@0.5 there from 2.8% to 20.6% with Indian-road accuracy almost unchanged (36.5%).
> - Showed that multi-country training changed Indian-road mAP@0.5 by only −0.3 points vs India-only training (37.0% vs 37.3%), and analysed 20 failure cases (box grouping, low contrast, shadows).
> - Built command-line tools that detect damage in photos and dashcam video, score road health (0–100) and export CSV reports from video; median model inference is 51.5 ms/image on a laptop CPU.
