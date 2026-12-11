# CLAUDE.md — PotholeSpotter

Road-damage detection with a YOLO model (model-only repo; the Streamlit UI was removed by the owner's choice). Portfolio project for a B.Tech CS student
targeting Computer Vision / ML Robotics and MLOps roles.

**Read `SPEC.md` fully before any work. Build phase by phase (SPEC Section 10).**

## Most important rule: the owner must understand everything
The owner is learning PyTorch, YOLO and computer vision through this project, and will be asked about
every part in interviews. So:
1. **Explain before you code.** At the start of each phase, explain in simple English what we are about
   to build and why (5–10 lines). Then build it.
2. **Small steps.** One file or one feature at a time. After each, say in 2–3 lines what it does.
3. **Comment the "why", not the "what".** Short comments where a beginner would get stuck.
4. **After each phase:** add a section to `docs/LEARNING_NOTES.md` with the concepts in plain English and
   **5 likely interview questions with short answers**. Then ask the owner 2 quick questions to check they
   understood. Do not start the next phase until the owner says they are ready.
5. Prefer simple, readable code over clever code. No unnecessary libraries or abstractions.

## Environment
- Owner's laptop: **Windows**, CPU only. Give **PowerShell** commands.
- Virtual env: `python -m venv .venv` then `.venv\Scripts\activate`
- **Training runs on Kaggle** (free GPU), not the laptop. Write the training notebook so the owner can
  upload it to Kaggle, attach the datasets, and run all cells. Tell the owner exactly which files to
  download from Kaggle afterwards and where to put them (`models/`, `results/`).
- **Datasets live on Kaggle, not the laptop.** All profiling, training and evaluation run in Kaggle
  notebooks with the datasets attached (Add Input / `kagglehub`), so nothing is downloaded. Only small
  outputs come back to the repo (`best.pt`, results, sample images). Exception: the small
  pothole-videos clips may be downloaded to `data/` (gitignored) for testing the app locally.
- Use the model: `python -m src.detector image.jpg` / `python -m src.video clip.mp4`

## Rules
- **Profile every dataset before using it** (SPEC Section 3). Never guess a label format or class mapping.
- Class IDs are fixed (SPEC Section 2). Every dataset is mapped to them.
- Never commit datasets, `runs/`, `.venv/` or weights over 50 MB.
- Report real numbers only. Never invent or round up metrics. If a run fails or results are poor, say so
  plainly — honest results are part of the portfolio.
- Keep training settings (model size, epochs, image size, seed) in one config cell at the top of the
  notebook, and record them with each result.
- Tests must run without the real model or datasets.
- Small, frequent commits with clear messages (`feat:`, `fix:`, `docs:`, `test:`, `exp:` for experiments).
  Suggest the commit message at the end of each step.
- Tick SPEC checkboxes as items finish.
