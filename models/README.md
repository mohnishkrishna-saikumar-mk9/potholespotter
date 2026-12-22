# models/

Both models are committed, so anyone who clones the repo can run them straight away. Their numbers are in
`results/experiments.md`.

| file | model | use it for | confidence |
|---|---|---|---|
| **`best.pt`** (default) | Run D2: Run B fine-tuned on BharatPotHole + India images | Indian roads and dashcams | 0.227 (default) |
| `run_b_all_countries.pt` | Run B: trained on all RDD2022 countries | roads in other countries | `--conf 0.243` |

`python -m src.detector road.jpg --weights models/run_b_all_countries.pt --conf 0.243` runs the second one.

- Other weights, e.g. `best_A_india.pt` (Run A), are gitignored. Download them from the Kaggle notebook output.
- Never commit weights over 50 MB.
