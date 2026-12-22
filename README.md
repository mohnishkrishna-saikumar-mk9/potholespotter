# 🛣️ PotholeSpotter

**Finds potholes and cracks in road photos and dashcam videos, and gives the road a health score from 0 to 100.**

Built with Python, PyTorch, YOLO and OpenCV. Trained on 29,000+ road photos on a free Kaggle GPU. Runs on a normal laptop.

<img src="docs/screenshots/video_rural_B_vs_D2.jpg" width="480" alt="The same rural road before and after fine-tuning: no boxes at first, then six pothole boxes">

*The same road with my first model (top, "Run B", finds nothing) and after fine-tuning on Indian
dashcam images (bottom, "Run D2", the default model).*

## What it does
- Detects 4 kinds of damage: **potholes** and **3 types of cracks** (along the road, across the road, web-like).
- Works on a **photo or a video**, and saves a copy with boxes drawn on the damage.
- Gives a **road health score**: 80–100 Good, 50–79 Fair, 0–49 Poor. More and bigger damage lowers it.
- **Warns you** when the model is unsure, so a "Good" score isn't trusted blindly.

## Results
The score is mAP@0.5, the usual accuracy measure for object detection (0 to 1, higher is better).

| Test images | First model | After fine-tuning (default model) |
|---|---|---|
| Indian dashcam videos (BharatPotHole) | 0.028 | **0.206** |
| Indian road photos (RDD2022) | 0.370 | 0.365 |
| Road photos from all countries (RDD2022) | **0.571** | 0.467 |

- **I found a data leak.** In the Indian dashcam dataset, 89 of the 93 test videos also appeared in the training
  data. I split it again by video, so the scores above are fair.
- **Better data helped most.** Fine-tuning on the clean split raised the dashcam score about 7 times. Bigger images,
  more data and stronger augmentation did not clearly beat it.
- **It is fast enough for a laptop:** 51.5 ms per photo (median) without a GPU.
- **It is not finished.** The model still misses about 3 in 4 potholes in the dashcam test, and it got worse on
  roads outside India, so the first model is included for those.

All 9 experiments (Runs A to F2), including the ones that failed: [results/experiments.md](results/experiments.md)

## Try it
You need Python and Git. These commands are for Windows PowerShell:

```powershell
git clone https://github.com/mohnishkrishna-saikumar-mk9/potholespotter.git
cd potholespotter
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.detector path\to\road.jpg --save out.jpg     # a photo
python -m src.video path\to\clip.mp4 --csv report.csv      # a video, up to 60 seconds
```

The trained models are already in the repo. Run the tests with `python -m pytest -q`.

## Find your way around

| I want to... | Go to |
|---|---|
| Understand how it works, or retrain it | [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) |
| See every experiment and number | [results/experiments.md](results/experiments.md) |
| See where the model fails, and why | [results/failures/](results/failures/README.md) |
| Learn the ideas in plain English | [docs/LEARNING_NOTES.md](docs/LEARNING_NOTES.md) |
| Choose between the two models | [models/README.md](models/README.md) |
| Read the code | [src/](src) (the detector), [scripts/](scripts) (training and testing) |

## Data and licence
- [RDD2022](https://www.kaggle.com/datasets/sreekaraditya/rdd2022-yolo-crackscan-v2) (CC BY-SA 4.0): training and testing.
- [BharatPotHole](https://www.kaggle.com/datasets/surbhisaswatimohanty/bharatpothole) (CC BY 4.0): fine-tuning and testing.
- [pothole-videos](https://www.kaggle.com/datasets/arnavsan7x24/pothole-videos): demo clips only (stock footage, as in the picture above).
- The code is under [AGPL-3.0](LICENSE), the same licence as Ultralytics YOLO.
