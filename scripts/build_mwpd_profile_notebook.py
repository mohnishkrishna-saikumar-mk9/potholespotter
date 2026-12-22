"""Build notebooks/02_profile_mwpd_kaggle.ipynb: profile the wet-pothole dataset for Run F.

Run: python scripts/build_mwpd_profile_notebook.py
"""
from notebook_cells import code, md, save_notebook, writefile

cells = [
    md("""
# PotholeSpotter - Phase 8: profile the wet-pothole dataset (before Run F)
Finds out which images are really new, whether any of them are in our test sets (leakage), and what the labels
look like. Inputs: `badri467/mwpd-rdd-india-japan-dataset`, `sreekaraditya/rdd2022-yolo-crackscan-v2`,
`surbhisaswatimohanty/bharatpothole`. Accelerator: None (CPU is enough). Save & Run All.
"""),
    writefile("profile_mwpd.py"),
    code("""
from pathlib import Path

def find(name):
    for depth in range(1, 6):
        hits = [p for p in Path("/kaggle/input").glob("/".join(["*"] * depth)) if p.is_dir() and p.name == name]
        if hits:
            return hits[0]
    raise FileNotFoundError(name)

mwpd, rdd, bharat = map(find, ("mwpd-rdd-india-japan-dataset", "rdd2022-yolo-crackscan-v2", "bharatpothole"))
"""),
    code('!python -u profile_mwpd.py "{mwpd}" --rdd "{rdd}" --bharat "{bharat}" --out /kaggle/working/mwpd'),
]

save_notebook(cells, "02_profile_mwpd_kaggle.ipynb")
