"""Build notebooks/run_d_kaggle.ipynb: the Phase 8 fine-tune notebook, currently set to Run F2.

Run F2 = Run E + stronger augmentation. Later runs use the same notebook: change only the config
cell (one change per run). Settings of the finished runs are in results/experiments.md.
Re-run this builder after editing any script in SCRIPTS (tests/test_finetune_notebook.py checks that you did).
Upload to Kaggle (File > Import Notebook), attach the three inputs, GPU T4 + Internet, Save & Run All.
Run: python scripts/build_finetune_notebook.py
"""
from notebook_cells import code, md, save_notebook, writefile

SCRIPTS = ("resize_copy.py", "make_india_split.py", "convert_bharatpothole.py", "evaluate.py", "pick_threshold.py",
           "profile_mwpd.py", "kaggle_finetune.py")

cells = [
    md("""
# PotholeSpotter - Phase 8, Run F2: does stronger augmentation help?
**Problem:** the model still misses many potholes on dashcam video, where light, camera angle and pothole size vary
more than in the training images.

**The one change from Run E:** stronger augmentation. Training images are changed at random a bit more each time they
are shown, so the model sees more variety. Validation and test images are never changed.

| argument | Ultralytics default (Run E) | Run F2 | imitates |
|---|---|---|---|
| hsv_v (brightness) | 0.4 | 0.5 | shade, glare, dusk |
| hsv_s (colour strength) | 0.7 | 0.6 | (slightly less colour change) |
| degrees (rotation) | 0 | 5 | a tilted camera |
| scale (zoom) | 0.5 | 0.6 | nearer and farther potholes |

| test set (mAP50) | Run B | Run D2 | Run E | Run F1 | Run F2 |
|---|---|---|---|---|---|
| BharatPotHole, split by video | 0.028 | 0.206 | 0.222 | 0.222 | ? |
| India (RDD2022) | 0.370 | 0.365 | 0.385 | 0.371 | ? |
| All countries (RDD2022) | 0.571 | 0.467 | 0.443 | 0.321 | ? |

Attach these inputs before running:
1. Dataset `sreekaraditya/rdd2022-yolo-crackscan-v2` (RDD2022 YOLO)
2. Dataset `surbhisaswatimohanty/bharatpothole`
3. Notebook output of the Run B training notebook (gives Run B's `best.pt`)

Settings: GPU T4, Internet ON. Download afterwards: `export_F2_augmentation.zip`.
"""),
    code("""
# Run F2 settings: Run E plus stronger augmentation.
# optimizer is explicit: with "auto", Ultralytics ignores lr0 on short trainings.
# Run B used SGD with lr0 0.01, so 0.001 is 10x gentler: small steps keep what Run B already learned.
CONFIG = {"run_name": "F2_augmentation",
          "wet_potholes": False,       # F1's extra images are left out: they cost too much on other countries
          "replay_from": "india",      # replay images from India only, as in D2 and E
          "bharat_split": "by_video",  # no video is in two splits, so the test can't be passed by memory
          "india_val_ratio": 1.0,      # validation: as many India images as BharatPotHole frames (max 641)
          "eval_run_b": False,         # Run B was already measured on this BharatPotHole test in D2 (0.028)
          "eval_all_test": True,       # also test on all countries: did it forget?
          "optimizer": "SGD", "lr0": 0.001, "epochs": 30, "patience": 8,
          "imgsz": 960, "batch": 16, "seed": 42, "workers": 4, "device": 0,  # as in Run E
          "india_ratio": 1.0,          # replay images per BharatPotHole train image
          "train_extra": {"hsv_v": 0.5, "hsv_s": 0.6, "degrees": 5, "scale": 0.6},  # THE change
          "ultralytics_version": "8.4.233"}
import json; json.dump(CONFIG, open("config.json", "w"), indent=2)
"""),
    code("!ls -d /kaggle/input/*/*/*  # check the inputs are attached"),
]
cells += [writefile(s) for s in SCRIPTS]
cells += [code('!pip install -q ultralytics=={CONFIG["ultralytics_version"]}\n'
               "!python -u kaggle_finetune.py config.json")]

if __name__ == "__main__":
    save_notebook(cells, "run_d_kaggle.ipynb")
