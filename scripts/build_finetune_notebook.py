"""Build notebooks/run_d_kaggle.ipynb: the Phase 8 fine-tune notebook, currently set to Run D3.

Run D3 = Run D2, but the replay images come from ALL countries (D2 forgot non-Indian roads).
Later runs use the same notebook: change only the config cell (one change per run).
Re-run this builder after editing any script in SCRIPTS (tests/test_finetune_notebook.py checks that you did).
Upload to Kaggle (File > Import Notebook), attach the three inputs, GPU T4 + Internet, Save & Run All.
Run: python scripts/build_finetune_notebook.py
"""
from notebook_cells import code, md, save_notebook, writefile

SCRIPTS = ("resize_copy.py", "make_india_split.py", "convert_bharatpothole.py", "evaluate.py", "kaggle_finetune.py")

cells = [
    md("""
# PotholeSpotter - Phase 8, Run D3: learn Indian dashcam roads without forgetting other countries
**Problem:** Run D2 learned BharatPotHole (mAP50 0.028 -> 0.206) but forgot other countries (all-country mAP50
0.571 -> 0.467), because all 5,161 "replay" images (old data mixed in as a reminder) were Indian.

**The one change in D3:** the replay images are picked from ALL countries' training images. It starts from Run B
again (not from D2), with the same settings as D2, so any difference comes from that change.

| test set | Run B | Run D2 | what we hope for in D3 |
|---|---|---|---|
| BharatPotHole, split by video | 0.028 | 0.206 | stays near D2 |
| India (RDD2022) | 0.370 | 0.365 | stays near both |
| All countries (RDD2022) | 0.571 | 0.467 | moves back towards Run B |

(mAP50. Only about 1 in 5 replay images will now be Indian, so India could drop a little: that is part of the test.)

Attach these inputs before running:
1. Dataset `sreekaraditya/rdd2022-yolo-crackscan-v2` (RDD2022 YOLO)
2. Dataset `surbhisaswatimohanty/bharatpothole`
3. Notebook output of the Run B training notebook (gives Run B's `best.pt`). Run D2's `best.pt` is not needed.

Settings: GPU T4, Internet ON. Download afterwards: `export_D3_replay_all.zip`.
"""),
    code("""
# Run D3 settings: identical to Run D2 except replay_from (and eval_all_test, which only adds a test at the end).
# optimizer is explicit: with "auto", Ultralytics ignores lr0 on short trainings.
# Run B used SGD with lr0 0.01, so 0.001 is 10x gentler: small steps keep what Run B already learned.
CONFIG = {"run_name": "D3_replay_all",
          "replay_from": "all",        # THE change: replay images from all countries ("india" = Run D2)
          "bharat_split": "by_video",  # no video is in two splits, so the test can't be passed by memory
          "india_val_ratio": 1.0,      # validation: as many India images as BharatPotHole frames (max 641)
          "eval_run_b": True,          # also test Run B on the new BharatPotHole test (should give 0.028 again)
          "eval_all_test": True,       # also test on all countries: did it forget?
          "optimizer": "SGD", "lr0": 0.001, "epochs": 30, "patience": 8,
          "imgsz": 640, "batch": 32, "seed": 42, "workers": 4, "device": 0,
          "india_ratio": 1.0,          # replay images per BharatPotHole train image (old name; the pool is replay_from)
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
