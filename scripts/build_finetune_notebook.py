"""Build notebooks/run_d_kaggle.ipynb: Phase 8 Run D (fine-tune Run B on BharatPotHole + India RDD2022).

Runs E and F use the same notebook: change only the config cell (one change per run).
Upload to Kaggle (File > Import Notebook), attach the three inputs, GPU T4 + Internet, Save & Run All.
Run: python scripts/build_finetune_notebook.py
"""
from notebook_cells import code, md, save_notebook, writefile

SCRIPTS = ("resize_copy.py", "make_india_split.py", "convert_bharatpothole.py", "evaluate.py", "kaggle_finetune.py")

cells = [
    md("""
# PotholeSpotter - Phase 8, Run D: fine-tune on BharatPotHole
Starts from Run B and fine-tunes it on BharatPotHole train + the same number of RDD2022 India train images,
then tests on BharatPotHole test (Run B scored mAP50 0.0248) and RDD2022 India test (Run B: 0.370).

Attach these inputs before running:
1. Dataset `sreekaraditya/rdd2022-yolo-crackscan-v2` (RDD2022 YOLO)
2. Dataset `surbhisaswatimohanty/bharatpothole`
3. Notebook output of the Run B training notebook (gives Run B's `best.pt`)

Settings: GPU T4, Internet ON. Download afterwards: `export_<run_name>.zip`.

**Runs E and F:** copy this notebook and change only the config cell, e.g.
E: `"run_name": "E_finetune_960", "imgsz": 960, "batch": 16`;
F: add `"train_extra": {"hsv_v": 0.5, "hsv_s": 0.6, "degrees": 5, "scale": 0.6}` (plus the extra data, see SPEC Phase 8).
"""),
    code("""
# Run D settings. optimizer is explicit: with "auto", Ultralytics ignores lr0 on short trainings.
# Run B used SGD with lr0 0.01, so 0.001 is 10x gentler: small steps keep what Run B already learned.
CONFIG = {"run_name": "D_finetune_bharat", "optimizer": "SGD", "lr0": 0.001, "epochs": 30, "patience": 8,
          "imgsz": 640, "batch": 32, "seed": 42, "workers": 4, "device": 0,
          "india_ratio": 1.0,      # India RDD2022 images per BharatPotHole train image (stops forgetting cracks)
          "train_extra": {},       # extra model.train() arguments for later runs (augmentation etc.)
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
