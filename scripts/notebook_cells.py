"""Tiny helpers shared by the notebook builders (build_*_notebook.py)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def writefile(script: str) -> dict:
    """A cell that writes scripts/<script> to Kaggle's disk, so the notebook carries an exact copy."""
    return code(f"%%writefile {script}\n" + (ROOT / "scripts" / script).read_text(encoding="utf-8"))


def save_notebook(cells: list[dict], name: str) -> Path:
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / name
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)
    return out
