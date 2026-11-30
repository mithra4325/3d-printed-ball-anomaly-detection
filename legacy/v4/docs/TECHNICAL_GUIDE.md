# ThangaBalls Technical Guide

## 1. Project Architecture
The ThangaBalls inspection pipeline separates hardware acquisition, dataset curation, offline PaDiM modeling, and edge ONNX Runtime inference into clean, decoupled stages:
1. **Hardware Control & Acquisition (`poc_spin_live.py`, `dataset/collect_session.py`)**: Drives the Arduino UNO rotor and Arducam Module 3 (IMX708) via Picamera2.
2. **Dataset Curation (`dataset/label_session.py`, `dataset/prepare_dataset.py`)**: Tracks physical ball identities, enforces explicit human labeling, crops an optional centered ball ROI without modifying raw images, and splits train/test strictly by physical ball ID.
3. **Training & Calibration (`training/train.py`, `training/evaluate.py`)**: Uses Anomalib `2.7.2.dev0` `Padim` (`resnet18`, `layer1`, `layer2`, `layer3`) with `Engine`, exports `.ckpt`, `.pt`, and `.onnx`, and calibrates anomaly thresholds on held-out validation balls.
4. **Edge Inference & Visualization (`inference/anomaly_detector.py`, `inference/benchmark_pi.py`)**: Runs CPU inference on Raspberry Pi 5 via `onnxruntime` (or PyTorch fallback), renders 3-panel heatmaps/overlays, and aggregates multi-view frame scores into a ball-level decision.

---

## 2. Existing Arduino & Raspberry Pi Workflow
1. Opening `/dev/ttyACM0` at `115200` baud resets the Arduino UNO and homes the lift servo; the UNO emits its `"MUP rotor"` banner.
2. The Pi locks camera autofocus, exposure, analogue gain, and white balance (`focus_and_lock`) and starts H.264 video recording (`spin.mp4`).
3. The Pi configures step spacing (`S10`), enables handshake mode (`W1`), and starts either a full cycle (`F`: `X360 -> Y450 -> X360`) or quick cycle (`G`: `X360 -> Y360`).
4. At each inspection stop, the UNO sends `CAP <index> <axis> <ball_deg> [light]`.
5. The Pi waits `--settle` seconds, captures a frame, optionally runs PaDiM inference, saves the image/visualization, and replies `K\n` so the UNO advances to the next angle.
6. On `DONE` or `ABORTED`, the Pi writes `frames.csv`, `sheet.jpg`, `stops.mp4`, and `inspection_report.json`.

---

## 3. Dataset Collection Process & Folder Structure
- Raw sessions are stored under `dataset/sessions/<ball_id>_<timestamp>/` with:
  - Original full-resolution JPEG images (`NNN_<axis>_<deg>.jpg`)
  - `frames.csv` (frame index, axis, ball degree, filename, timestamp)
  - `metadata.json` (physical `ball_id`, `label`, camera parameters, step size)
  - `sheet.jpg`, `spin.mp4`, `stops.mp4`
- Prepared Anomalib dataset structure under `dataset/`:
  - `train/good/` — normal frames from training balls only
  - `test/good/` — normal frames from separate test balls
  - `test/defect/` — frames from defective balls
  - `ground_truth/defect/` — optional binary PNG defect masks matching test defect stems
  - `splits.csv` & `manifest.json` — full traceability of every frame back to its physical ball ID and view coordinates.

---

## 4. How to Collect Normal and Defective Balls
- **Target initial dataset**: 15–20 defect-free physical balls (~120 images per full cycle) and 5–10 defective physical balls covering realistic surface defects (scratches, pits, blobs, discoloration, layer delamination).
- **Important rules**:
  - Use a unique `--ball-id` per physical ball (e.g., `normal_01`, `defect_01`).
  - `collect_session.py` defaults `--label unlabeled` so a successful motor cycle is never falsely assumed defect-free.
  - Review `sheet.jpg` or raw frames before marking a session with `dataset/label_session.py --label normal|defective`.
  - Keep ball placement consistent (`--aim` crosshair check before runs).

---

## 5. How PaDiM + ResNet18 Anomaly Detection Works
- **ResNet18 Backbone**: Pretrained on ImageNet (`pre_trained=True`), extracts multi-scale feature maps from `layer1` (fine texture/edges), `layer2` (mid-level surface structure), and `layer3` (broader semantic context).
- **Embedding Construction**: `layer2` and `layer3` maps are bilinearly/nearest-neighbor upsampled to `layer1` spatial resolution (`56x56` for `224x224` input) and concatenated, then randomly subsampled to `n_features=100` dimensions (paper default for ResNet18) to keep covariance matrices compact.
- **Distribution Modeling (PaDiM Training)**: Instead of gradient-descent CNN weight updates, PaDiM performs a single pass over normal training frames and estimates a multivariate Gaussian $(\mu_{ij}, \Sigma_{ij})$ at every patch coordinate $(i, j)$ with Tikhonov regularization.
- **Inference & Localization**: For each test frame, PaDiM computes the Mahalanobis distance at every patch $(i, j)$, upsamples the distance grid to input resolution, and applies Gaussian smoothing (`sigma=4`) to produce:
  - Pixel-level `anomaly_map` (heatmap highlighting unusual surface regions)
  - Image-level `pred_score` (maximum of `anomaly_map`)

---

## 6. Handling Rotation-Related Variability (Phase 8)
Because PaDiM learns position-specific Gaussians $(\mu_{ij}, \Sigma_{ij})$, lighting/roller appearance or anisotropic 3D-print layer lines can shift as the ball rotates along X vs Y axes.
- `training/train.py --mode both` trains:
  - **Mode A (`global`)**: One PaDiM model across all 120 views.
  - **Mode B (`axis`)**: Separate PaDiM models for `X`-axis and `Y`-axis rotations (also supports `pass` and 90° `sector` grouping).
- `training/evaluate.py` logs per-axis False Positive Rates and writes `results/rotation_variability_comparison.json`, recommending the mode with higher F1/AUROC and lower normal false-positive rate on your validation balls.

---

## 7. Evaluation, Threshold Calibration & Model Export
- **Threshold Calibration**: `training/evaluate.py` never uses an arbitrary `0.5` threshold. When both normal and defective validation balls exist, it searches validation-ball scores for the F1-optimal threshold; when only normal balls exist, it computes a provisional `max(p99, mean + 3*std)` threshold and explicitly warns that defect-detection metrics are not yet established.
- **Metrics Saved**: Image-level AUROC, Precision, Recall, F1-score, Confusion Matrix, False Positive Rate, per-axis FPR, and Pixel-level AUROC (when `ground_truth/defect/` masks are provided).
- **Export Formats**: `train.py` saves Lightning `.ckpt`, Anomalib Torch `.pt`, and ONNX `.onnx` (via `dynamo=True` with `Resize` + `Normalize` embedded inside the ONNX graph).

---

## 8. Raspberry Pi 5 Inference & Multi-View Ball Decision
- **Backend**: `onnxruntime` (`CPUExecutionProvider`, 4 intra-op threads) runs on Raspberry Pi 5 CPU without CUDA.
- **Live Serial Safety**: Model loading occurs before the Arduino cycle starts. During each `CAP` stop, capture and inference are wrapped so `uno.send('K')` executes in a `finally` block even on inference failure.
- **Ball-Level Decision Policy**: To prevent one noisy frame or specular reflection from falsely rejecting a good ball, `summarize_ball_inspection()` classifies a ball as:
  - `DEFECTIVE` if `anomalous_predictions >= 2` (`--min-anomalous-frames`), **or** any frame has `score / threshold >= 1.5` (`--severe-factor`).
  - `NORMAL_WITH_WARNING` if exactly 1 borderline frame exceeds threshold (`1.0 <= ratio < 1.5`).
  - `NORMAL` if all frames are below threshold.

---

## 9. Known Limitations & Future Improvements
1. **Unlabeled Existing Data**: Only PoC marker-ball runs existed at integration time; real clean and defective 3D-printed ball sessions must be collected before production deployment.
2. **Background Sensitivity**: Because rollers and motor housings sit adjacent to the ball, consistent ball positioning and ROI cropping (`cx=0.478, cy=0.714, box_frac_h=0.54`) are important; adding a circular ball segmentation mask would further eliminate background roller false positives.
3. **Specular Glare**: Shiny white filament under the dome LED can produce highlights; dual-light (`DF` + `DOME` in `mup_capture.py`) or polarized illumination can reduce false positives.
4. **`MUP_Rotor.ino` Missing on Pi**: Keep a copy of the Arduino sketch inside this workspace for version control and reproducibility.
