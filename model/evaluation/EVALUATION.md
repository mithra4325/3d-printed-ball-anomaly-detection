# Evaluation: radial_padim_v5

Training data: 19 good images (phone photos (Galaxy S23 FE), hand-held, varied backgrounds - NOT the rig camera).
Threshold: **28.44** (max of 19 leave-one-group-out held-out good scores x 1.1).

| | Images | Flagged as defect | Score range |
|---|---:|---:|---|
| Good balls (each scored by a model that never saw it) | 19 | 0 | 13.7 – 25.9 |
| Defect balls | 11 | 3 | 20.9 – 35.5 |

AUROC (held-out good vs defect): **0.938** (1.0 = every defect scores above every good ball).

Check `defect_heatmaps.jpg` by eye: a defect only counts as found if the magenta circle (hottest point) sits on the real defect.

## Choosing the threshold (trade-off)

Lower threshold = more defects caught, but more good balls sent to REWORK. The model's default is the strict one (no good ball flagged in the held-out test). For each threshold below, the good-ball numbers come from held-out scores.

| Threshold | Defects caught | Good balls flagged (false REWORK) |
|---:|---:|---:|
| 28.44 (model default) | 3/11 | 0/19 |
| 24.07 | 8/11 | 2/19 |
| 19.04 | 11/11 | 5/19 |
| 15.74 | 11/11 | 9/19 |

Change it with `python3 training/set_threshold.py <value>`; the choice belongs to the client (cost of a missed defect vs cost of re-checking a good ball).

## Per image

| Image | Class | Score | Verdict | Suspected type |
|---|---|---:|---|---|
| 20261125_131929 | defect | 35.5 | DEFECT | dent / flat / other |
| 20261125_131658 | defect | 31.3 | DEFECT | dent / flat / other |
| 20261127_161038 | defect | 30.3 | DEFECT | pit / hole |
| 20261127_160718 | defect | 27.9 | OK |  |
| 20261127_161121 | defect | 26.7 | OK |  |
| 20261127_161133 | defect | 26.1 | OK |  |
| 20261127_161107 | defect | 25.1 | OK |  |
| 20261127_161046 | defect | 24.4 | OK |  |
| 20261125_131949 | defect | 23.5 | OK |  |
| 20261127_161052 | defect | 22.2 | OK |  |
| 20261125_131916 | defect | 20.9 | OK |  |
| 20261127_160758 | good | 25.9 | OK |  |
| 20261127_161009 | good | 25.0 | OK |  |
| 20261127_160202 | good | 23.8 | OK |  |
| a355a9ad-0304-4e70-80f6-544f8544528a | good | 22.1 | OK |  |
| 20261127_160155 | good | 19.1 | OK |  |
| 9b957977-e8e5-4ed5-9a24-b93aa1fe29a4 | good | 18.9 | OK |  |
| 20261127_161021 | good | 17.8 | OK |  |
| 20261127_160129 | good | 17.5 | OK |  |
| 20261127_160834 | good | 16.7 | OK |  |
| 1057dbd2-56b7-4458-8b37-70c4856d98a3 | good | 15.7 | OK |  |
| a0ff0dc3-c7c6-4012-9d3b-7a859c35df6e | good | 15.6 | OK |  |
| 20261127_160140 | good | 15.3 | OK |  |
| 20261127_160643 | good | 14.5 | OK |  |
| 20261125_132021 | good | 14.4 | OK |  |
| 20261127_160303 | good | 14.4 | OK |  |
| 20261127_160837 | good | 14.0 | OK |  |
| 20261125_132016 | good | 13.9 | OK |  |
| 20261127_160640 | good | 13.8 | OK |  |
| fe595216-d987-440b-962b-72836eec24a9 | good | 13.7 | OK |  |
