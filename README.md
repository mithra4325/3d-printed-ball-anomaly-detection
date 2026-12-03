# ThangaBalls · PoC ball inspection (v5)

Raspberry Pi 5 + Arducam Module 3 + Arduino UNO (MUP_Rotor firmware v4) proof-of-concept for the
AI gold-ball inspection system. The rig spins a Ø16 mm 3D-printed ball 360° about X and then Y,
takes a picture every 20° (38 per ball), and decides **OK** or **REWORK**.

> **Status: honest summary (30 Nov 2026)**
> The shipped model was trained **from scratch** on the 19 usable good photos in the team's
> `Good ball` folder (one overexposed photo excluded). These are **hand-held phone photos**, not
> rig-camera pictures. Tested fairly (each good photo scored by a model that never saw it):
> **0 / 19 good balls flagged, 3 / 11 defect balls caught at the default threshold**, AUROC 0.94.
> On 9 of 11 defect photos the hottest point of the heatmap sits on the real defect.
> It demonstrates the method; it will **not** be reliable on the rig until it is retrained on
> rig scans ([Retraining on rig pictures](#retraining-on-rig-pictures), about one hour of capture).

![Live Dashboard](docs/01_dashboard_ready.png)

## Contents

```
dashboard/                  live PyQt5 inspection dashboard + rig entrypoint
  poc_spin_live.py          entry point: calibrate / test / scan / dashboard
  inspection_gui.py         Live Inspection & Frames / Setup GUI (Fast, Stop-and-shoot, Max precision)
capture/
  rig.py                    Arduino rotor, Pi camera (auto/per-frame framing, focus & exposure), flicker test
config/                     calibrated rig framing (camera.json) and calibration snapshots
model/                      complete anomaly detection model: code, data, weights & evaluation
  thangaball/               preprocessing, ONNX ResNet18 features, Radial PaDiM, BallInspector
  training/                 prepare_dataset.py, train.py, evaluate.py, set_threshold.py
  tools/                    export_backbone.py (PC), benchmark.py
  backbone/                 ResNet18 feature extractor (ONNX, 11 MB) + metadata JSON
  radial_padim_v5/          trained model: model_manifest.json, padim_stats.npz, held-out scores
  data/                     index.csv, data_quality.csv, prepared/{good,defect}/*.png
  evaluation/               EVALUATION.md, REPORT_v5.md, heatmaps, histogram, metrics JSON/CSV
working_demo/               upload working demo photos/ and videos/ here
docs/                       screenshots, calibration visuals, and demo recordings
reports/batches/            per-batch inspection CSV logs (ignored in git)
tests/test_smoke.py         automated smoke checks
legacy/v4/                  archived v4 reference code and docs
```

## Setup on the Pi

```bash
git clone https://github.com/mithra4325/3d-printed-ball-anomaly-detection.git
cd 3d-printed-ball-anomaly-detection
bash setup_pi.sh                      # apt packages + .venv + check
source .venv/bin/activate
python3 tests/test_smoke.py           # 4 x ok
```

No torch, no Anomalib and no internet are needed on the Pi: the feature extractor is the ONNX file
in `model/backbone/`.

## First time on the rig (or after the camera moves)

```bash
python3 dashboard/poc_spin_live.py --calibrate      # place a GOOD ball; writes config/camera.json
python3 dashboard/poc_spin_live.py --flicker-test   # still ball, 100 frames: must say STABLE
python3 dashboard/poc_spin_live.py --test           # one picture -> runs/test.jpg with focus / brightness
```

* **Calibrate** takes a wide picture, finds the ball and sets the sensor crop so the ball is
  centred and fills 75 % of the picture. Check `config/calibration_check.jpg`.
* **Focus and exposure** are measured on the ball (not on the brackets), adjusted until the ball
  brightness is about 125 / 255, then locked (exposure, gain, white balance, lens position) and
  written into every scan's `metadata.json` and `frames.csv`.
* **Flicker test** fails if the ball brightness varies by more than ±2 grey levels (std) or
  8 levels (range). The v4 scans swung 3 → 101 → 0. That needs a constant-current DC LED supply;
  software can't fix it. If the log warns *gain ≥ 8*, add light: noise raises anomaly scores.

## Daily use: the dashboard

```bash
python3 dashboard/poc_spin_live.py        # opens the dashboard when a display is attached
```

**Operator tab** shows only what the client asked for:

| Shown | Why |
|---|---|
| **OK / REWORK** for the last ball, with the reason ("suspected scratch / crack", "BALL NOT FOUND", …) | 2-way sort decision |
| Worst picture with heatmap, axis and angle where it was found | lets the operator confirm a REWORK |
| Batch ID (typed by operator) and Ball ID (auto) | traceability |
| Inspected / OK / Rework / Rework % | batch quality |
| Last cycle time and balls/min vs the **21 balls/min** full-machine target | throughput |
| Last 20 balls | quick history |
| Status lights: camera, rotor, model, "camera settings match model" | is the result trustworthy |

**Engineering tab**: focus (manual / sweep), re-lock exposure, flicker test, scan mode
(fast / stop-and-shoot), degrees between pictures, keep pictures of OK balls, save spin video,
per-picture scores and heatmaps of the last ball, system log.

**Records:** every ball is appended to `reports/batches/<batch>.csv` (time, batch, ball, verdict,
reason, worst score/threshold, pictures, timings, model hash, exposure / gain / lens, run folder).
*Export batch report* saves a copy. Each scan folder `runs/<time>/` keeps `frames.csv`,
`inspection.csv`, `metadata.json`, `sheet.jpg` and `worst_overlay.jpg`. All pictures are kept for
REWORK balls; for OK balls they are deleted unless *Keep pictures* is ticked.

### Decision rule

A ball is **REWORK** if any of these is true:
- 2 or more pictures are over the threshold;
- 1 picture is at least 1.5 × the threshold;
- the ball is not found in any picture;
- pictures are missing (fewer than 38).

Otherwise it is **OK**. A single picture slightly over the threshold gives OK with a warning. Doubt is
always REWORK.

## How the model works

1. **Find and crop the ball.** A circle search finds the ball. The picture is cropped around it at a
   fixed scale (ball = 87 % of the crop width) and its colour is normalised, so position, size,
   white balance and exposure no longer matter. Only the inner 80 % of the ball radius is scored,
   because the rim is blurred and reflects the surroundings. *(In v4 the rollers and brackets were
   scored, which is why every frame was flagged.)*
2. **Describe every small patch.** ResNet18, pretrained on ImageNet and not retrained, turns the crop
   into a 56 × 56 grid of 100-number descriptions (layers 1–3), as in PaDiM.
3. **Learn "normal" per ring (radial PaDiM).** Patches are grouped into 6 rings around the ball
   centre. For each ring a Gaussian (mean and covariance) is fitted on good balls only, using every
   good picture rotated in 30° steps and mirrored. A ball can face any way, so ring statistics are
   rotation-proof and need far fewer pictures than per-pixel PaDiM. This is the "radial PaDiM" from
   the design report.
4. **Score.** Each patch is scored by its Mahalanobis distance to its ring's Gaussian. The result is
   blurred into a heatmap, and the picture's score is the highest value inside the scored disc.
5. **Threshold.** Each good picture is scored by a model trained without it (leave-one-out). The
   threshold is the highest of those held-out scores × 1.10. Training-image scores are never used,
   because they are too optimistic: the max is 19.9 for training images against 25.9 held out.
6. **Suspected type.** The shape of the hot area gives a label: long → scratch / crack; small and
   dark → pit / hole; large → rough surface / deformation; otherwise dent / flat / other. It is always
   shown as *suspected*.

## Results of the shipped model

Full details are in [`model/evaluation/EVALUATION.md`](model/evaluation/EVALUATION.md) and [`model/evaluation/REPORT_v5.md`](model/evaluation/REPORT_v5.md).

| Threshold | Defects caught | Good balls flagged |
|---:|---:|---:|
| **28.44 (default, strict)** | 3 / 11 | 0 / 19 |
| 24.07 | 8 / 11 | 2 / 19 |
| 19.04 | 11 / 11 | 5 / 19 |

The client chooses the operating point: the cost of a missed defect against the cost of re-checking
a good ball. To change it, run `python3 model/training/set_threshold.py 24.07 --why "..."`.

![Defect heatmaps](model/evaluation/defect_heatmaps.jpg)

## Retraining on rig pictures

This is the most important next step. The model must see the same camera, light and framing it
will judge.

```bash
# 1. after --calibrate and a STABLE flicker test, capture scans (one folder each)
python3 dashboard/poc_spin_live.py --scan --label good_A_1      # repeat: >= 3 good balls x 3-5 scans,
                                                                # re-seat the ball in a new orientation each time
python3 dashboard/poc_spin_live.py --scan --label defect_R8     # each defect ball x 2 scans

# 2. prepare (folders are read non-recursively; each scan stays together)
python3 model/training/prepare_dataset.py \
    --good   runs/20261201_1010* runs/20261201_1011* ... \
    --defect runs/20261201_1030* ...
#    -> check model/evaluation/dataset_sheet.jpg and model/data/data_quality.csv

# 3. train from scratch (sectors: the rig light always comes from the same side)
python3 model/training/train.py --sectors 4 --source-note "rig, Arducam IMX708, calibrated 2026-12-01"

# 4. evaluate and LOOK at model/evaluation/defect_heatmaps.jpg: the magenta circle must sit on the defect
python3 model/training/evaluate.py
```

Aim for 300 or more good pictures (about 8 scans). The manifest records the rig camera settings of
the training scans, and the dashboard's *Camera settings* light turns red if live settings drift
from them.

## Firmware

The Arduino sketch `MUP_Rotor.ino` (v4: `S`, `V`, `Q` fast scan with `M` marks, `G` / `CAP` / `K`
stop-and-shoot, `!` abort) was not in the project zip, so it is not in this repository. Add it under
`firmware/` when convenient. The serial protocol is unchanged from v4.

## Limitations

* **Trained on phone photos.** The shipped model has never seen a rig picture; retrain before you
  trust it on the rig.
* **Small test set.** 11 defect and 19 good photos. Report results as counts, not as an accuracy
  percentage. Demonstrating ≥ 98 % detection needs about 149 defect balls with 0 misses.
* **PoC sensitivity.** It is shown on printed Ø16 mm balls with 0.4 mm and larger defects, not on
  30 µm defects on Ø1.5–3 mm gold.
* **Speed.** About 190 ms per picture on a 2-core PC, roughly 7 s per ball. Measure on the Pi with
  `python3 model/tools/benchmark.py runs/<scan>`.
* **Defect type is a rough shape-based guess.** Labelling defects would allow a real classifier
  later.
