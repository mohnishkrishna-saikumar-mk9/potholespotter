"""Phase 3 on Kaggle, one go: Run A (India only) -> Run C (BharatPotHole) -> 20 failure examples.

Needs as Kaggle inputs: the RDD2022 YOLO dataset, the BharatPotHole dataset, and the OUTPUT of the Run B
notebook (for B's best.pt). Runs kaggle_run.py for Run A with config_A.json (same settings as Run B, only
the training data changes), so A and B are a fair comparison.

    python -u kaggle_phase3.py config_A.json
"""
from __future__ import annotations

import csv
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")


def sh(*args: str) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def find_dir(name: str) -> Path:
    for depth in range(1, 6):
        hits = [p for p in INPUT.glob("/".join(["*"] * depth)) if p.is_dir() and p.name == name]
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not attached: Add Input -> search for it")


def find_run_b_weights() -> Path:
    hits = sorted(p for p in INPUT.rglob("best.pt") if "B_all" in str(p))
    if not hits:
        raise FileNotFoundError("Run B best.pt not found: Add Input -> Your Work -> PotholeSpotter Run B train")
    return hits[0]


def india_map50(csv_path: Path) -> float:
    with open(csv_path) as f:
        return next(float(r["mAP50"]) for r in csv.DictReader(f) if r["class"] == "all")


def main() -> None:
    results = WORK / "results"
    weights_b = find_run_b_weights()
    print("Run B weights:", weights_b, flush=True)

    # Run A: train on India only, evaluate on the same India test as Run B (also exports export_A_*.zip).
    sh(sys.executable, "-u", "kaggle_run.py", sys.argv[1])
    weights_a = next((WORK / "runs").glob("A_*/weights/best.pt"))
    run_a = weights_a.parent.parent.name

    # Run C: both models on BharatPotHole's test split (pothole only, different Indian dashcam).
    bharat = Path("/tmp/bharat")
    if not (bharat / "data.yaml").exists():
        sh(sys.executable, "-u", "convert_bharatpothole.py", str(find_dir("bharatpothole")), "--out", str(bharat))
    for name, w in ((f"C_{run_a}_bharat_test", weights_a), ("C_B_all_yolo26n_bharat_test", weights_b)):
        sh(sys.executable, "-u", "evaluate.py", "--weights", str(w), "--data", str(bharat / "data.yaml"),
           "--split", "test", "--name", name, "--out", str(results), "--device", "0")

    # Failures: from whichever model scored higher on the India test (B's score copied in from its run).
    map_a = india_map50(results / f"{run_a}_india_test.csv")
    map_b = 0.370  # Run B India test mAP50, results/experiments.md
    best_name, best_w = (run_a, weights_a) if map_a > map_b else ("B_all_yolo26n", weights_b)
    print(f"India test mAP50: A={map_a:.3f} B={map_b:.3f} -> failures from {best_name}", flush=True)
    sh(sys.executable, "-u", "find_failures.py", "--weights", str(best_w),
       "--list", str(WORK / "splits" / "india_test.txt"), "--out", str(WORK / "failures"), "--n", "20",
       "--conf", "0.35", "--device", "0")
    (WORK / "failures" / "model_used.txt").write_text(f"{best_name}\n{best_w}\n")

    # One zip with everything new: Run A export folder, Run C tables, failures.
    out = WORK / "phase3"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(WORK / "export" / run_a, out / run_a)
    shutil.copytree(results, out / "metrics", ignore=shutil.ignore_patterns("val_plots"))
    shutil.copytree(WORK / "failures", out / "failures")
    shutil.make_archive(str(WORK / "export_phase3"), "zip", out)
    print("DONE ->", WORK / "export_phase3.zip", flush=True)


if __name__ == "__main__":
    main()
