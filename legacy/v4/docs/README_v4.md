# ThangaBalls — PaDiM + ResNet18 Anomaly Detection Pipeline

Clean standalone workspace for 3D-printed ball surface inspection using an Arduino UNO dual-axis rotor (`MUP_Rotor.ino` firmware), Raspberry Pi 5 + Arducam Module 3 (IMX708), and Anomalib **PaDiM + ResNet18** running on CPU via ONNX Runtime (`backbone.onnx` + `padim_stats.npz`).

---

## Project Structure

```text
ThangaBalls/
├── poc_spin_live.py            # Live capture + optional --inspect PaDiM integration
├── mup_capture.py              # Earlier v2 capture script (with frames/s and frames/min)
├── backups/                    # Untouched originals of poc_spin_live.py & mup_capture.py
├── setup_env.sh                # Creates local .venv (--system-site-packages) + installs deps
├── requirements.txt            # Python package requirements
├── dataset/
│   ├── session_utils.py        # Session metadata, frames.csv parsing, ROI & view grouping
│   ├── collect_session.py      # Tracked per-ball capture wrapper (defaults to unlabeled)
│   ├── label_session.py        # List, import, and explicitly mark sessions normal/defective
│   ├── prepare_dataset.py      # Ball-level train/test splitter (no ball leakage)
│   ├── sessions/               # Clean capture sessions (starts with good_ball_01)
│   ├── train/good/             # Prepared ROI-cropped normal training frames
│   ├── test/good/              # Prepared normal test frames (separate physical balls)
│   ├── test/defect/            # Prepared defective test frames
│   └── ground_truth/defect/    # Optional pixel masks for defect localization eval
├── training/
│   ├── common.py               # Manifest/CSV helpers
│   ├── train.py                # Anomalib PaDiM + ResNet18 trainer + .ckpt/.pt/.onnx export
│   └── evaluate.py             # Validation threshold calibration, metrics, model comparison
├── inference/
│   ├── anomaly_detector.py     # ONNX Runtime / PyTorch inference, heatmaps & ball decision
│   └── benchmark_pi.py         # Raspberry Pi 5 CPU latency & RSS memory benchmark
├── models/                     # Trained model bundles (.ckpt, .pt, backbone.onnx, padim_stats.npz)
├── results/                    # Evaluation reports and verification previews
└── documentation/              # Audit, change log, and technical guide
```

---

## 1. Setup in a New Workspace Location

After moving or opening `ThangaBalls/` in its destination folder:

```bash
cd /path/to/ThangaBalls
bash setup_env.sh
source .venv/bin/activate
```

*(Note: `--system-site-packages` ensures Raspberry Pi OS `picamera2`, `libcamera`, and `pyserial` remain accessible inside `.venv`.)*

---

## 2. Capture & Dataset Workflow

1. **Aim camera (no motor motion)**:
   ```bash
   .venv/bin/python poc_spin_live.py --aim
   ```

2. **Capture additional normal or defective balls** (120 frames each):
   ```bash
   .venv/bin/python dataset/collect_session.py --ball-id good_ball_02 --label normal --settle 0.15 --no-preview
   .venv/bin/python dataset/collect_session.py --ball-id defect_ball_01 --label defective --settle 0.15 --notes "surface crack" --no-preview
   ```

3. **Build ROI-cropped Anomalib splits** (default ROI `cx=0.507, cy=0.715, box_frac_h=0.52` matches current dome alignment):
   ```bash
   .venv/bin/python dataset/prepare_dataset.py --test-ball-ratio 0.25 --seed 42
   ```

4. **Train PaDiM + ResNet18 sequentially** (keeps RAM usage safe on Raspberry Pi 5 4 GB):
   ```bash
   .venv/bin/python training/train.py --mode global --image-size 224 --batch-size 16 --num-workers 0 --onnx-mode hybrid
   .venv/bin/python training/train.py --mode axis --image-size 224 --batch-size 16 --num-workers 0 --onnx-mode hybrid
   ```

5. **Evaluate & calibrate thresholds** (requires held-out normal + defective test balls):
   ```bash
   .venv/bin/python training/evaluate.py
   ```

6. **Run offline or live inspection**:
   ```bash
   .venv/bin/python inference/anomaly_detector.py \
     --model-dir models/padim_resnet18_global \
     --input dataset/sessions/good_ball_01_20261126_112643 \
     --out-dir results/offline_check

   .venv/bin/python poc_spin_live.py --inspect --model-dir models/padim_resnet18_axis --ball-id inspect_001
   ```
