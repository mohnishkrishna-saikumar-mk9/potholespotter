"""Build notebooks/run_d_kaggle.ipynb: the Phase 8 fine-tune notebook, currently set to Run E.

Run E = Run D2 at image size 960 instead of 640. Later runs use the same notebook: change only the config cell
(one change per run). Settings of the finished runs D, D2 and D3 are in results/experiments.md.
Re-run this builder after editing any script in SCRIPTS (tests/test_finetune_notebook.py checks that you did).
Upload to Kaggle (File > Import Notebook), attach the three inputs, GPU T4 + Internet, Save & Run All.
Run: python scripts/build_finetune_notebook.py
"""
from notebook_cells import code, md, save_notebook, writefile

SCRIPTS = ("resize_copy.py", "make_india_split.py", "convert_bharatpothole.py", "evaluate.py", "pick_threshold.py",
           "kaggle_finetune.py")

cells = [
    md("""
# PotholeSpotter - Phase 8, Run E: does a bigger image size find more small potholes?
**Problem:** Run D2 still misses about 3 in 4 potholes on BharatPotHole (recall 0.252). Many are small and far away.

**The one idea in E:** train and test at 960 px instead of 640. Each pothole then covers 1.5x more pixels in each
direction, so it is easier for the network to pick up. Batch drops from 32 to 16 so the bigger images fit in GPU
memory. Everything else is Run D2, including the start from Run B.

**Limit to know about:** BharatPotHole images are only 640x640, so at 960 they are enlarged. That makes potholes
bigger for the network but adds no new detail. RDD2022's larger photos (India 720x720, Norway about 4040x2035)
do keep more real detail.

| test set (mAP50) | Run B, 640 | Run D2, 640 | Run E, 960 |
|---|---|---|---|
| BharatPotHole, split by video | 0.028 | 0.206 | ? |
| India (RDD2022) | 0.370 | 0.365 | ? |
| All countries (RDD2022) | 0.571 | 0.467 | ? |

Attach these inputs before running:
1. Dataset `sreekaraditya/rdd2022-yolo-crackscan-v2` (RDD2022 YOLO)
2. Dataset `surbhisaswatimohanty/bharatpothole`
3. Notebook output of the Run B training notebook (gives Run B's `best.pt`). Run D2's `best.pt` is not needed.

Settings: GPU T4, Internet ON. Download afterwards: `export_E_finetune_960.zip`.
"""),
    code("""
# Run E settings: Run D2 with imgsz 960 (and batch 16 so it fits in GPU memory).
# optimizer is explicit: with "auto", Ultralytics ignores lr0 on short trainings.
# Run B used SGD with lr0 0.01, so 0.001 is 10x gentler: small steps keep what Run B already learned.
CONFIG = {"run_name": "E_finetune_960",
          "imgsz": 960,                # THE change (Run D2: 640)
          "batch": 16,                 # Run D2: 32. Ultralytics adds up gradients to 64 images in both cases
          "replay_from": "india",      # replay images from India only, as in D2 (D3 used "all")
          "bharat_split": "by_video",  # no video is in two splits, so the test can't be passed by memory
          "india_val_ratio": 1.0,      # validation: as many India images as BharatPotHole frames (max 641)
          "eval_run_b": False,         # Run B was already measured on this BharatPotHole test in D2 (0.028)
          "eval_all_test": True,       # also test on all countries: did it forget?
          "optimizer": "SGD", "lr0": 0.001, "epochs": 30, "patience": 8,
          "seed": 42, "workers": 4, "device": 0,
          "india_ratio": 1.0,          # replay images per BharatPotHole train image
          "train_extra": {},           # extra model.train() arguments for later runs (augmentation etc.)
          "ultralytics_version": "8.4.233"}
import json; json.dump(CONFIG, open("config.json", "w"), indent=2)
"""),
    code("!ls -d /kaggle/input/*/*/*  # check the 3 inputs are attached"),
]
cells += [writefile(s) for s in SCRIPTS]
cells += [code('!pip install -q ultralytics=={CONFIG["ultralytics_version"]}\n'
               "!python -u kaggle_finetune.py config.json")]

if __name__ == "__main__":
    save_notebook(cells, "run_d_kaggle.ipynb")
