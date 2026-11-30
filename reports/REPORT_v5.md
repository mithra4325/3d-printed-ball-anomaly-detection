# ThangaBalls v5: rebuild, training and evaluation report

Date: 30 Nov 2026. Scope: the PoC rig software (capture, inspection model, dashboard).

## 1. Why v5

The v4 pipeline flagged every frame of every live ball as defective (38 / 38). The 30 Nov
diagnosis found four causes:

1. **Framing mismatch.** The model was fitted on one ball from the old v3 setup (1536 × 864,
   fixed ROI crop). Live v4 frames are 768 × 768, with different framing, scale and exposure, and the
   ROI crop was switched off for v4.
2. **No ball crop or mask.** Anomaly peaks landed on the rollers and brackets. The apparent v3
   separation (good 8–11, defect 160–213) came from the rig shifting between sessions: the
   background differed by 35.5 grey levels against 12.9 inside the ball.
3. **Threshold scale mismatch.** Thresholds came from Anomalib training scores, which are on a
   different scale from the ONNX runner used live.
4. **Camera instability.** The ball sat low in the frame, touching the bottom edge, and the framing
   changed between sessions. Focus was not reliably locked, gain reached 16, brightness swung
   3 → 101 → 0 (flicker), and none of the settings were recorded.

## 2. What changed

| Problem | v5 fix |
|---|---|
| Framing differs between sessions | `--calibrate` centres the ball and sizes it to 75 % of the picture; the result is saved in `config/camera.json` |
| Background scored | Each picture is cropped to the ball at a fixed scale; only the inner 80 % of the radius is scored |
| White balance / exposure differences | Each crop is colour-normalised |
| Focus / exposure metered on brackets | Both are measured on the ball, then locked and recorded per scan |
| Flicker | `--flicker-test` (STABLE / FLICKER) |
| Per-pixel PaDiM needs aligned, plentiful data | Radial PaDiM: one Gaussian per ring, rotation augmentation |
| Threshold from training scores | Threshold from leave-one-out held-out good scores |
| Anomalib / torch needed at run time | ONNX Runtime only; the backbone ships as ONNX |
| Dashboard showed everything | Operator tab with client-relevant items only; Engineering tab for the rest; per-ball CSV records |
| Old models | Deleted. Trained from scratch; only the ImageNet ResNet18 feature extractor is pretrained |

## 3. Data

`Good ball` folder: **20 good** and **11 defect** photos (Galaxy S23 FE, hand-held, on floor,
leather, palm, between fingers). The defect images live in the `Defect` subfolder and are read
separately (non-recursive), so the two classes are never mixed.

* **Ball finding:** all 31 balls were found and centred (checked by eye: `reports/dataset_sheet.jpg`).
* **Excluded:** 1 good photo, `20261127_160805`, which is overexposed (96 % of the ball clipped white).
* **Used:** 19 good (training, leave-one-out) and 11 defect (testing only, never training).

## 4. Training

* **Augmentation:** 19 good photos × 24 views (12 rotations × mirror) = 456 crops. Patches per ring
  range from 14.6 k (centre) to 166 k (outer).
* **Model:** 6 rings, 1 sector, 100 features, covariance regularisation 0.01.
* **Held-out good scores** (each photo scored by a model trained without it): 13.7 – 25.9, median 15.7.
* **Threshold:** 25.86 × 1.10 = **28.44**.
* **Colour normalisation:** turning it on barely changed the spread of held-out good scores
  (max/median 1.67 → 1.64). It is kept because it protects against exposure drift on the rig.
  This was the only setting compared, and it was judged on good balls only.

## 5. Results

| | Images | Flagged | Scores |
|---|---:|---:|---|
| Good (held-out) | 19 | **0** | 13.7 – 25.9 |
| Defect | 11 | **3** | 20.9 – 35.5 |

AUROC **0.938**: a random defect photo outscores a random good photo 94 % of the time.

At the strict default threshold most defects are missed. Their scores overlap with the two
highest-scoring good photos: one on black leather with a different colour cast, one showing the
pole spiral. Lower thresholds trade misses for false REWORKs:

| Threshold | Defects caught | Good flagged |
|---:|---:|---:|
| 28.44 (default) | 3 / 11 | 0 / 19 |
| 24.07 | 8 / 11 | 2 / 19 |
| 19.04 | 11 / 11 | 5 / 19 |

**Where the model looks (checked by eye in `defect_heatmaps.jpg`):**
* **On the defect (9 / 11):** the two seam cracks (161107, 161121), the rough and bumpy poles
  (131929, 161038, 161046, 161133), the ring pattern (160718), the rough edge (161052) and the
  rough patch (131658).
* **Not on the defect:** 131916.
* **Unclear:** 131949.

So the model mostly finds the right place, but its scores separate weakly on this data.

## 6. Dashboard test

Offscreen, with a simulated camera replaying photos and no rotor:
* **Good ball:** OK. Its pictures were deleted, and its records and overlay were kept.
* **Defect ball:** REWORK, "suspected pit / hole", 5 of 38 pictures over threshold. All its
  pictures were kept.
* **Batch CSV:** written correctly for both.

Screenshots: `dashboard_operator.png`, `dashboard_operator_ok.png`, `dashboard_engineering.png`.
The cycle times in the screenshots come from phone photos on a 2-core cloud machine, not from the rig.

## 7. Next steps

1. Run `--calibrate`, then `--flicker-test`. If it reports FLICKER, fit a DC LED supply first.
2. Capture at least 3 good balls × 3–5 scans and every defect ball × 2 scans on the rig, then retrain
   with `--sectors 4` (README, *Retraining on rig pictures*).
3. Agree the operating threshold with the client using the trade-off table.
4. Run `tools/benchmark.py` on the Pi and record per-ball time.
