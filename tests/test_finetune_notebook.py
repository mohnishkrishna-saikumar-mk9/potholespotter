"""The Kaggle notebook carries copies of our scripts. Check the copies are current and the settings are Run F2's.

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


def test_run_f2_changes_only_the_augmentation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the config cell writes config.json into the current folder
    exec(next(c for c in code_cells() if "CONFIG = " in c), {})
    f2 = json.loads(Path("config.json").read_text())
    run_e = json.loads(D2_CONFIG.read_text()) | {"imgsz": 960, "batch": 16}  # Run E = D2 at image size 960
    assert f2.pop("train_extra") == {"hsv_v": 0.5, "hsv_s": 0.6, "degrees": 5, "scale": 0.6}
    assert f2.pop("wet_potholes") is False
    assert f2.pop("replay_from") == "india"  # what D2 did before the option existed
    run_e.pop("train_extra", None)
    for cfg in (run_e, f2):  # names and test choices do not affect the training
        for key in ("run_name", "scripts_commit", "eval_run_b", "eval_all_test"):
            cfg.pop(key, None)
    assert f2 == run_e
