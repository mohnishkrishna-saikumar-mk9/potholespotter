"""Build notebooks/phase3_kaggle.ipynb: Run A (India-only), Run C (BharatPotHole test), 20 failure cases.

Upload it to Kaggle (File > Import Notebook), attach the three inputs, turn on GPU T4 + Internet,
then Save Version > Save & Run All. Run: python scripts/build_phase3_notebook.py
"""
from notebook_cells import code, md, save_notebook, writefile

SCRIPTS = ("resize_copy.py", "make_india_split.py", "evaluate.py", "kaggle_run.py",
           "convert_bharatpothole.py", "find_failures.py", "kaggle_phase3.py")

cells = [
    md("""
# PotholeSpotter - Phase 3 (Run A, Run C, failure analysis)
Attach these inputs before running:
1. Dataset `sreekaraditya/rdd2022-yolo-crackscan-v2` (RDD2022 YOLO)
2. Dataset BharatPotHole
3. Notebook output `PotholeSpotter Run B train` (gives Run B's best.pt)

Settings: GPU T4, Internet ON. Output to download afterwards: `export_phase3.zip`.
"""),
    code("""
# Run A uses the SAME settings as Run B; only the training data changes (India images only).
CONFIG = {"run_name": "A_india_yolo26n", "train_on": "india", "model": "yolo26n.pt", "epochs": 50,
          "patience": 10, "imgsz": 640, "batch": 32, "seed": 42, "workers": 4, "device": 0,
          "ultralytics_version": "8.4.233"}
import json; json.dump(CONFIG, open("config.json", "w"), indent=2)
"""),
    code("!ls -d /kaggle/input/*/*/*  # check the 3 inputs are attached"),
]
cells += [writefile(s) for s in SCRIPTS]
cells += [code('!pip install -q ultralytics=={CONFIG["ultralytics_version"]}\n'
               "!python -u kaggle_phase3.py config.json")]

if __name__ == "__main__":
    save_notebook(cells, "phase3_kaggle.ipynb")
