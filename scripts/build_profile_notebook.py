"""Build notebooks/01_profile_kaggle.ipynb from scripts/profile_dataset.py.

Why: Kaggle can't see our repo, so the notebook carries a copy of the script (%%writefile).
Generating it means the notebook copy can never drift from the real script.
Re-run after editing profile_dataset.py:   python scripts/build_profile_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
script = (ROOT / "scripts" / "profile_dataset.py").read_text(encoding="utf-8")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


cells = [
    md("""
# PotholeSpotter — Phase 1: profile the datasets (on Kaggle)

**Goal:** see what is really inside each dataset *before* training. That means the label format, class
counts, image sizes, and whether file names still show the country, so we never guess.

**How to run:**
1. On Kaggle: **Create → New Notebook → File → Import Notebook**, and upload this file.
2. Right sidebar → **Add Input**, then add these 3 datasets:
   `sreekaraditya/rdd2022-yolo-crackscan-v2`, `surbhisaswatimohanty/bharatpothole`, `arnavsan7x24/pothole-videos`
3. Accelerator: **None** (CPU is enough; save your GPU hours for training).
4. **Run All**. RDD2022 is big, so allow a few minutes.
5. Download `profile.zip` from the Output panel (details in the last cell).
"""),
    md("""
## 1. Settings
The Kaggle IDs (`owner/name`) of the datasets we profile. This is the only cell you'd edit.
"""),
    code("""
DATASETS = {
    "rdd2022": "sreekaraditya/rdd2022-yolo-crackscan-v2",
    "bharatpothole": "surbhisaswatimohanty/bharatpothole",
    "pothole_videos": "arnavsan7x24/pothole-videos",
}
OUT = "/kaggle/working/profile"   # everything we save goes here -> downloadable output
N_SAMPLES = 5                     # images with boxes drawn, per dataset
"""),
    md("""
## 2. Write the profiling script to disk
This is an exact copy of `scripts/profile_dataset.py` from the repo (generated automatically).
It counts files, reads labels, counts boxes per class, checks image sizes and draws boxes on samples.
"""),
    code("%%writefile profile_dataset.py\n" + script),
    md("""
## 3. Find where Kaggle mounted each dataset
Attached datasets appear read-only under `/kaggle/input/`, so nothing is downloaded. The exact sub-folder
can vary, so we search for it instead of hard-coding it. If one isn't attached, we try `kagglehub`.
"""),
    code("""
from pathlib import Path

def find_dataset(slug: str) -> Path:
    name = slug.split("/")[1]
    for depth in range(1, 5):  # look a few levels down for a folder with the dataset's name
        hits = [p for p in Path("/kaggle/input").glob("/".join(["*"] * depth)) if p.is_dir() and p.name == name]
        if hits:
            return hits[0]
    import kagglehub  # fallback: needs Internet ON in notebook settings
    return Path(kagglehub.dataset_download(slug))

paths = {key: find_dataset(slug) for key, slug in DATASETS.items()}
for key, p in paths.items():
    print(f"{key:15s} -> {p}")
"""),
    md("""
## 4. Profile RDD2022 (main training data, ~47K images)
Look for: class names in `data.yaml`, **boxes per class** (which damage is rare?), and **filename
prefixes**. If they show `India`, `Japan`, ..., we can build the India-only split.
"""),
    code('!python -u profile_dataset.py "{paths[\'rdd2022\']}" --name rdd2022 --out {OUT}/rdd2022 --samples {N_SAMPLES}'),
    md("""
## 5. Profile BharatPotHole (Indian dashcam potholes)
Its label format is **unknown**. This tells us if it's YOLO `.txt`, Pascal VOC `.xml` or COCO `.json`,
and what the class is called, so we know whether to convert it.
"""),
    code('!python -u profile_dataset.py "{paths[\'bharatpothole\']}" --name bharatpothole --out {OUT}/bharatpothole --samples {N_SAMPLES}'),
    md("""
## 6. Profile pothole-videos (app demo clips)
We only need the resolution, fps and length here. The app limits videos to 60 s.
"""),
    code('!python -u profile_dataset.py "{paths[\'pothole_videos\']}" --name pothole_videos --out {OUT}/pothole_videos'),
    md("""
## 7. Zip the results for download
"""),
    code("""
import shutil
shutil.make_archive("/kaggle/working/profile", "zip", OUT)
print("Done -> /kaggle/working/profile.zip")
"""),
    md("""
## Next steps (back on the laptop)
1. Output panel (right sidebar) → `/kaggle/working/profile.zip` → **Download**.
2. Unzip it into the repo at `docs/samples/` so you get `docs/samples/rdd2022/`, `docs/samples/bharatpothole/`, ...
3. Tell Claude it's there. Claude reads the three `report.txt` files and writes the findings into SPEC Section 3.
"""),
]

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = ROOT / "notebooks" / "01_profile_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
