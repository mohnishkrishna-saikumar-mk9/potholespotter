# models/

- **`best.pt`** (5.5 MB) is the shipped model: YOLO26n trained on all countries (Run B). It **is committed**, so
  anyone who clones the repo can run the model straight away. Its numbers are in `results/experiments.md`.
- Other weights, e.g. `best_A_india.pt` (Run A), are gitignored. Download them from the Kaggle notebook output.
- Never commit weights over 50 MB.
