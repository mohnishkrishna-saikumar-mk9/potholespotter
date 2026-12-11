"""Build the Hugging Face Space folder and (optionally) upload it.

Why a separate folder: the Space only needs the app, `src/`, the model and the result images, not the
notebooks, tests or the project README. Copying just those keeps the Space small and the build fast.

Usage (PowerShell, from the project root):
    python scripts/deploy_space.py --build build/space                      # just build, to inspect
    python scripts/deploy_space.py --build build/space --repo USER/potholespotter   # build + upload

Uploading needs `pip install huggingface_hub` and a one-time `hf auth login` (you paste a write token;
the script never sees it, huggingface_hub reads it from your user folder).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def files_to_copy() -> list[tuple[Path, str]]:
    """(source file, path inside the Space)."""
    out: list[tuple[Path, str]] = []
    for f in (ROOT / "deploy" / "huggingface").iterdir():  # Dockerfile, README.md (Space card), requirements.txt
        out.append((f, f.name))
    out.append((ROOT / "app" / "streamlit_app.py", "app/streamlit_app.py"))
    for f in sorted((ROOT / "src").glob("*.py")):
        out.append((f, f"src/{f.name}"))
    out.append((ROOT / "models" / "best.pt", "models/best.pt"))  # Run B, the model the app ships
    # Results page: the write-up, two plots per run, and the failure gallery.
    out.append((ROOT / "results" / "experiments.md", "results/experiments.md"))
    for run in sorted(d for d in (ROOT / "results").iterdir() if (d / "results.png").exists()):
        for name in ("results.png", "confusion_matrix_normalized.png"):
            out.append((run / name, f"results/{run.name}/{name}"))
    fails = ROOT / "results" / "failures"
    for f in sorted(fails.glob("failure_*.jpg")) + [fails / "failures.csv", fails / "README.md"]:
        out.append((f, f"results/failures/{f.name}"))
    return out


def build(dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    for src, rel in files_to_copy():
        if not src.exists():
            raise FileNotFoundError(f"missing {src}")
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"built {dest} ({len(files_to_copy())} files, {size / 1e6:.1f} MB)")


def upload(folder: Path, repo: str) -> None:
    from huggingface_hub import HfApi  # imported here so --build works without it

    api = HfApi()
    # Creates the Space the first time (Docker type, public); does nothing if it already exists.
    api.create_repo(repo_id=repo, repo_type="space", space_sdk="docker", exist_ok=True)
    url = api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="space",
                                commit_message="Deploy PotholeSpotter")
    print("uploaded:", url)
    print("Space page: https://huggingface.co/spaces/" + repo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", type=Path, default=ROOT / "build" / "space", help="folder to build the Space in")
    ap.add_argument("--repo", help="Space id, e.g. USER/potholespotter (omit to only build)")
    args = ap.parse_args()
    build(args.build)
    if args.repo:
        upload(args.build, args.repo)


if __name__ == "__main__":
    main()
