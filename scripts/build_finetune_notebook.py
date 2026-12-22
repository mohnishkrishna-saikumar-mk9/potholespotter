"""Build notebooks/run_d_kaggle.ipynb: the Phase 8 fine-tune notebook, currently set to Run F1.

Run F1 = Run D2 + wet and water-filled potholes (MWPD). Later runs use the same notebook: change only the config
cell (one change per run). Settings of the finished runs are in results/experiments.md.
Re-run this builder after editing any script in SCRIPTS (tests/test_finetune_notebook.py checks that you did).
Upload to Kaggle (File > Import Notebook), attach the four inputs, GPU T4 + Internet, Save & Run All.
Run: python scripts/build_finetune_notebook.py
"""
from notebook_cells import code, md, save_notebook, writefile

SCRIPTS = ("resize_copy.py", "make_india_split.py", "convert_bharatpothole.py", "evaluate.py", "pick_threshold.py",
           "profile_mwpd.py", "kaggle_finetune.py")

cells = [
    md("""
# PotholeSpotter - Phase 8, Run F1: do wet potholes in training help?
**Problem:** water-filled potholes are often missed, and RDD2022 has almost none to learn from.

**The one change from Run D2:** about 2,900 extra pothole images from MWPD (Multi-Weather Pothole Detection) are
added to the training images. Validation, all tests and all settings stay the same, including image size 640.

**Leakage guard:** the Kaggle dataset also contains RDD2022 images, 1,851 of them from OUR test set. Only the MWPD
images are used, minus any that look the same as a test image.

| test set (mAP50) | Run B | Run D2 | Run F1 |
|---|---|---|---|
| BharatPotHole, split by video | 0.028 | 0.206 | ? |
| India (RDD2022) | 0.370 | 0.365 | ? |
| All countries (RDD2022) | 0.571 | 0.467 | ? |

Attach these inputs before running:
1. Dataset `sreekaraditya/rdd2022-yolo-crackscan-v2` (RDD2022 YOLO)
2. Dataset `surbhisaswatimohanty/bharatpothole`
3. Dataset `badri467/mwpd-rdd-india-japan-dataset` (only needed when wet_potholes is True)
4. Notebook output of the Run B training notebook (gives Run B's `best.pt`)

Settings: GPU T4, Internet ON. Download afterwards: `export_F1_wet_potholes.zip`.
"""),
    code("""
# Run F1 settings: Run D2 plus wet_potholes.
# optimizer is explicit: with "auto", Ultralytics ignores lr0 on short trainings.
# Run B used SGD with lr0 0.01, so 0.001 is 10x gentler: small steps keep what Run B already learned.
CONFIG = {"run_name": "F1_wet_potholes",
          "wet_potholes": True,        # THE change: add the MWPD pothole images to the training images
          "replay_from": "india",      # replay images from India only, as in D2 (D3 used "all")
          "bharat_split": "by_video",  # no video is in two splits, so the test can't be passed by memory
          "india_val_ratio": 1.0,      # validation: as many India images as BharatPotHole frames (max 641)
          "eval_run_b": False,         # Run B was already measured on this BharatPotHole test in D2 (0.028)
          "eval_all_test": True,       # also test on all countries: did it forget?
          "optimizer": "SGD", "lr0": 0.001, "epochs": 30, "patience": 8,
          "imgsz": 640, "batch": 32, "seed": 42, "workers": 4, "device": 0,
          "india_ratio": 1.0,          # replay images per BharatPotHole train image
          "train_extra": {},           # extra model.train() arguments for later runs (augmentation etc.)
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
