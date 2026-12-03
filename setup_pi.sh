#!/usr/bin/env bash
# One-time setup on the Raspberry Pi 5.  Usage:  bash setup_pi.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "Installing system packages (camera, Qt, serial, ffmpeg)..."
sudo apt-get update
sudo apt-get install -y python3-picamera2 python3-pyqt5 python3-serial python3-venv ffmpeg

echo "Creating .venv (with system packages so picamera2 / PyQt5 are visible)..."
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-pi.txt

echo "Checking..."
PYTHONPATH="$PWD:$PWD/model" .venv/bin/python - <<'EOF'
import cv2, numpy, onnxruntime, PIL
from thangaball.detector import BallInspector
i = BallInspector()
print("ENV READY  opencv", cv2.__version__, "| onnxruntime", onnxruntime.__version__,
      "| model", i.manifest["name"], "threshold", i.threshold)
EOF
echo
echo "Next:  .venv/bin/python dashboard/poc_spin_live.py --calibrate"
