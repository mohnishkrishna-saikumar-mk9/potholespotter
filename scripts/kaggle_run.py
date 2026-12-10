"""Run one whole experiment on Kaggle in one go: prepare -> split -> train -> evaluate -> export.

Same steps as notebooks/train_kaggle.ipynb, as one script. Used when the notebook is driven by Claude
through the browser (a file upload isn't possible there, so short pasted cells write these scripts and run this).
Reads settings from config.json (written by the notebook's config cell) so they are saved with the results.

    python -u kaggle_run.py config.json
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
LOCAL = Path("/tmp/rdd640")


def sh(*args: str) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def find_dataset(name: str) -> Path:
    for depth in range(1, 6):
        hits = [p for p in Path("/kaggle/input").glob("/".join(["*"] * depth)) if p.is_dir() and p.name == name]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not attached: Add Input -> search for it")


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text())
    run = cfg["run_name"]
    print("CONFIG", json.dumps(cfg), flush=True)

    import torch
    assert torch.cuda.is_available(), "No GPU! Settings -> Accelerator -> GPU"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    # 1. Shrink images once onto the fast local disk (Norway photos are 4040x2035).
    rdd = find_dataset("rdd2022-yolo-crackscan-v2")
    if not (LOCAL / "val" / "images").exists():
        sh(sys.executable, "-u", "resize_copy.py", str(rdd), "--out", str(LOCAL), "--splits", "train", "val")

    # 2. Lists: test = India images of the labelled val/ split; train/ split 90/10 (seed 42).
    results = WORK / "results"
    results.mkdir(parents=True, exist_ok=True)
    out = subprocess.run([sys.executable, "-u", "make_india_split.py", str(LOCAL), "--out", str(WORK / "splits")],
                         check=True, capture_output=True, text=True).stdout
    print(out, flush=True)
    (results / "splits.txt").write_text(out)

    import yaml
    data_yaml = WORK / "splits" / f"data_{cfg['train_on']}.yaml"
    d = yaml.safe_load(data_yaml.read_text())
    d["test"] = str(WORK / "splits" / "all_test.txt")
    alltest_yaml = WORK / "splits" / "data_alltest.yaml"
    alltest_yaml.write_text(yaml.safe_dump(d, sort_keys=False))

    # 3. Train: fine-tune the COCO-pretrained model.
    from ultralytics import YOLO
    model = YOLO(cfg["model"])
    model.train(data=str(data_yaml), epochs=cfg["epochs"], patience=cfg["patience"], imgsz=cfg["imgsz"],
                batch=cfg["batch"], seed=cfg["seed"], deterministic=True, workers=cfg["workers"],
                device=cfg["device"], project=str(WORK / "runs"), name=run, exist_ok=True, plots=True)
    run_dir = WORK / "runs" / run
    best = run_dir / "weights" / "best.pt"

    # 4. Evaluate once on the test sets.
    for name, yml in ((f"{run}_india_test", data_yaml), (f"{run}_all_test", alltest_yaml)):
        sh(sys.executable, "-u", "evaluate.py", "--weights", str(best), "--data", str(yml), "--split", "test",
           "--name", name, "--out", str(results), "--device", "0")

    # 5. Export one zip: best.pt, curves, tables, config.
    export = WORK / "export" / run
    if export.exists():
        shutil.rmtree(export)
    export.mkdir(parents=True)
    (export / "config.json").write_text(json.dumps(cfg, indent=2))
    shutil.copy(best, export / "best.pt")
    for f in run_dir.iterdir():
        if f.is_file():
            shutil.copy(f, export / f.name)
    shutil.copytree(results, export / "metrics", ignore=shutil.ignore_patterns("val_plots"))
    shutil.make_archive(str(WORK / f"export_{run}"), "zip", export)
    print("DONE ->", WORK / f"export_{run}.zip", flush=True)


if __name__ == "__main__":
    main()
