"""The Kaggle notebook carries copies of our scripts. Check the copies are current and the settings are Run E's.

Why: the notebook once stayed on an old copy of kaggle_finetune.py, which would have silently ignored new settings.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D2_CONFIG = ROOT / "results" / "D2_videosplit_bharat" / "config.json"


def code_cells() -> list[str]:
    nb = json.loads((ROOT / "notebooks" / "run_d_kaggle.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_embedded_scripts_are_current():
    embedded = [c for c in code_cells() if c.startswith("%%writefile ")]
    assert embedded
    for cell in embedded:
        first_line, body = cell.split("\n", 1)
        name = first_line.split()[1]
        script = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert body.strip() == script.strip(), f"{name} changed: run python scripts/build_finetune_notebook.py"


def test_run_e_changes_only_the_image_size(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the config cell writes config.json into the current folder
    exec(next(c for c in code_cells() if "CONFIG = " in c), {})
    run_e = json.loads(Path("config.json").read_text())
    d2 = json.loads(D2_CONFIG.read_text())
    assert (run_e.pop("imgsz"), run_e.pop("batch")) == (960, 16)  # smaller batch only so it fits in memory
    assert run_e.pop("replay_from") == "india"  # what D2 did before the option existed
    d2.pop("imgsz"), d2.pop("batch")
    for cfg in (d2, run_e):  # names and test choices do not affect the training
        for key in ("run_name", "scripts_commit", "eval_run_b", "eval_all_test"):
            cfg.pop(key, None)
    assert run_e == d2
