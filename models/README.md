# models/

Put the trained weights here as **`models/best.pt`** (downloaded from the Kaggle notebook output in Phase 2).

`*.pt` files are gitignored. A YOLO nano `best.pt` is only ~6 MB, so we may commit it on purpose
(`git add -f models/best.pt`) so the deployed app works. Never commit weights over 50 MB.
