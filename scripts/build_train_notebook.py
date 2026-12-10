"""Build notebooks/train_kaggle.ipynb (the training notebook the owner runs on Kaggle).

The notebook embeds exact copies of resize_copy.py, make_india_split.py and evaluate.py.
Re-run after editing any of them:   python scripts/build_train_notebook.py
"""
from notebook_cells import code, md, save_notebook, writefile

cells = [
    md("""
# PotholeSpotter — training notebook (Kaggle GPU)

Trains a YOLO detector on RDD2022 road damage and measures it on **Indian roads**.
One notebook serves every experiment: change `train_on` in the config cell (`"all"` = Run B, `"india"` = Run A).

**How to run (once per experiment):**
1. Kaggle → **Create → New Notebook → File → Import Notebook**, and upload this file.
2. Right sidebar → **Add Input** → `sreekaraditya/rdd2022-yolo-crackscan-v2`.
3. **Settings → Accelerator → GPU T4 x2** (or P100). **Settings → Internet → On** (needed to install
   Ultralytics and download the pretrained weights; Kaggle asks for phone verification the first time).
4. Edit the config cell if needed, then **Save Version → "Save & Run All (Commit)"**. This runs in the
   background (up to 12 h) and keeps the outputs even if you close the browser.
5. When it's done: open the version → **Output** → download `export_<run_name>.zip` (see the last cell).
"""),
    md("""
## 1. Config — every setting in one place
These values are saved to `config.json` next to the results, so every number in `results/` can be traced
back to the exact settings that produced it.

- `model`: pretrained starting weights (transfer learning). `yolo26n.pt` = YOLO26 nano, the newest and
  smallest family in this Ultralytics version. `yolo11n.pt` is the alternative.
- `epochs`: maximum passes over the training images. `patience`: stop early if validation mAP hasn't
  improved for this many epochs (prevents wasting GPU time and overfitting).
- `imgsz`: images are resized to 640 px (YOLO's standard). `batch`: images per training step.
- `seed` + `deterministic`: same seed means the same shuffling and augmentation, so the run is reproducible.
"""),
    code("""
CONFIG = {
    "run_name": "B_all_yolo26n",   # A_india_yolo26n for Run A
    "train_on": "all",             # "all" = Run B (all countries) | "india" = Run A (India only)
    "model": "yolo26n.pt",
    "epochs": 50,
    "patience": 10,
    "imgsz": 640,
    "batch": 32,
    "seed": 42,
    "workers": 4,                  # Kaggle GPU machines have 4 CPU cores
    "device": 0,                   # first GPU
    "ultralytics_version": "8.4.233",  # same as the laptop, so best.pt loads there without surprises
}
CONFIG
"""),
    md("""
## 2. Install Ultralytics (pinned version) and check the GPU
Pinning the version means the notebook behaves the same next month. If no GPU shows up, stop and turn
on the accelerator: training on CPU would take days.
"""),
    code("""
!pip install -q ultralytics=={CONFIG["ultralytics_version"]}
import torch, ultralytics
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__)
assert torch.cuda.is_available(), "No GPU! Settings -> Accelerator -> GPU, then restart."
print("GPU:", torch.cuda.get_device_name(0))
"""),
    md("""
## 3. Write the project scripts to disk
Exact copies of `scripts/*.py` from the repo (generated automatically), so Kaggle runs the same tested code.
"""),
    writefile("resize_copy.py"),
    writefile("make_india_split.py"),
    writefile("evaluate.py"),
    md("""
## 4. Find the attached RDD2022 dataset
Attached datasets are mounted read-only under `/kaggle/input/`, so nothing is downloaded.
"""),
    code("""
from pathlib import Path

def find_dataset(name: str) -> Path:
    for depth in range(1, 5):
        hits = [p for p in Path("/kaggle/input").glob("/".join(["*"] * depth)) if p.is_dir() and p.name == name]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not attached: Add Input -> search for it")

RDD = find_dataset("rdd2022-yolo-crackscan-v2")
RDD
"""),
    md("""
## 5. Shrink images once onto the fast local disk
`/kaggle/input` is a slow network disk, and some Norway photos are 4040×2035. YOLO would re-read and
shrink them every epoch, so we do it **once** (longest side → 640 px) into `/tmp/rdd640`. Labels are
copied unchanged because YOLO coordinates are fractions. Only `train/` and `val/` are needed: `test/`
has no labels (SPEC 3.1). Takes roughly 10–20 min.
"""),
    code("""
LOCAL = Path("/tmp/rdd640")
if not (LOCAL / "val" / "images").exists():   # skip if this session already did it
    !python -u resize_copy.py "{RDD}" --out {LOCAL} --splits train val
else:
    print("already prepared:", LOCAL)
"""),
    md("""
## 6. Build the train / val / test lists
- **test** = India images from the labelled `val/` split (shared by Runs A and B, so they're comparable).
- **train / val** = `train/` split 90/10 with seed 42. Val is only used to pick the best epoch.
The printed counts (images and boxes per class) are saved to `splits.txt`. They show how few potholes
the India test set has, which matters when reading the scores.
"""),
    code("""
!mkdir -p /kaggle/working/results
!python -u make_india_split.py {LOCAL} --out /kaggle/working/splits | tee /kaggle/working/results/splits.txt

# Extra yaml whose `test` = ALL countries' val images, for a second, broader score.
import yaml
d = yaml.safe_load(open(f"/kaggle/working/splits/data_{CONFIG['train_on']}.yaml"))
d["test"] = "/kaggle/working/splits/all_test.txt"
yaml.safe_dump(d, open("/kaggle/working/splits/data_alltest.yaml", "w"), sort_keys=False)
DATA_YAML = f"/kaggle/working/splits/data_{CONFIG['train_on']}.yaml"
print(open(DATA_YAML).read())
"""),
    md("""
## 7. Train (fine-tune the pretrained model)
Each epoch: the model sees every training image once (with random augmentation such as mosaic, flips and
colour changes), then is scored on the validation set. Ultralytics keeps `best.pt` (the best validation
epoch) and `last.pt`.

Watch the losses go down and mAP50 go up. If val mAP stalls for `patience` epochs, training stops early.

*If the session dies mid-way:* run cells 1–6 again, then
`YOLO("/kaggle/working/runs/<run_name>/weights/last.pt").train(resume=True)`.
"""),
    code("""
from ultralytics import YOLO

model = YOLO(CONFIG["model"])
model.train(
    data=DATA_YAML, epochs=CONFIG["epochs"], patience=CONFIG["patience"], imgsz=CONFIG["imgsz"],
    batch=CONFIG["batch"], seed=CONFIG["seed"], deterministic=True, workers=CONFIG["workers"],
    device=CONFIG["device"], project="/kaggle/working/runs", name=CONFIG["run_name"], exist_ok=True, plots=True,
)
RUN_DIR = Path("/kaggle/working/runs") / CONFIG["run_name"]
BEST = RUN_DIR / "weights" / "best.pt"
print("best weights:", BEST, BEST.exists())
"""),
    md("""
## 8. Evaluate on the test sets (touched only now, once)
1. **India test** is the main number for the experiments.
2. **All-country test** is a broader reference.
Both print a per-class table (precision, recall, mAP50, mAP50-95) and save `.csv` + `.md` files.
"""),
    code("""
RUN = CONFIG["run_name"]
!python -u evaluate.py --weights {BEST} --data {DATA_YAML} --split test --name {RUN}_india_test --out /kaggle/working/results --device 0
!python -u evaluate.py --weights {BEST} --data /kaggle/working/splits/data_alltest.yaml --split test --name {RUN}_all_test --out /kaggle/working/results --device 0
"""),
    md("""
## 9. Export everything we need into one zip
`best.pt` (~5 MB), training curves, confusion matrix, PR curve, `results.csv` (loss and mAP per epoch),
`args.yaml` (Ultralytics' full settings), our `config.json`, the split counts and the metric tables.
"""),
    code("""
import json, shutil
EXPORT = Path("/kaggle/working/export") / RUN
if EXPORT.exists():
    shutil.rmtree(EXPORT)
EXPORT.mkdir(parents=True)
json.dump(CONFIG, open(EXPORT / "config.json", "w"), indent=2)
shutil.copy(BEST, EXPORT / "best.pt")
for f in RUN_DIR.iterdir():
    if f.is_file():                                   # results.csv, args.yaml, *.png, *.jpg
        shutil.copy(f, EXPORT / f.name)
shutil.copytree("/kaggle/working/results", EXPORT / "metrics", ignore=shutil.ignore_patterns("val_plots"))
shutil.make_archive(f"/kaggle/working/export_{RUN}", "zip", EXPORT)
print("Done ->", f"/kaggle/working/export_{RUN}.zip")
!ls -la {EXPORT} {EXPORT}/metrics
"""),
    md("""
## Next steps (back on the laptop)
1. Download `export_<run_name>.zip` from the Output panel.
2. Unzip it. Put `best.pt` at `models/best.pt`, and everything else in `results/<run_name>/`.
3. Tell Claude. Claude adds the numbers to `results/experiments.md`, exactly as measured.
"""),
]

save_notebook(cells, "train_kaggle.ipynb")
