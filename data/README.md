# data/

| File | What it is |
|---|---|
| `prepared/good/*.png`, `prepared/defect/*.png` | Wide crops (336 px, ball centred, radius 98.8 px) made by `training/prepare_dataset.py`; `train.py` and `evaluate.py` read these |
| `index.csv` | One row per source image: class, group, ball position, brightness / clipping / sharpness, included, reason |
| `data_quality.csv` | Only the excluded or flagged images, with the reason |

Current contents come from the team's `Good ball` folder: 20 good phone photos (1 excluded:
overexposed) and 11 defect photos from its `Defect` subfolder. The raw 12 MP photos (141 MB) are not
in the repository; keep them in `data/raw/` (ignored by git) if you want to re-run
`prepare_dataset.py`.

`train.py` and `evaluate.py` only need the `prepared/` crops and `index.csv`.
