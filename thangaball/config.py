"""Rig camera configuration (config/camera.json), written by `poc_spin_live.py --calibrate`.

It holds the framing (sensor crop that centres the ball), the locked camera settings, and the
expected ball size, so every session captures pictures the same way and the dashboard can warn
when the live settings differ from the ones the model was trained with.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMERA_JSON = ROOT / "config" / "camera.json"

DEFAULTS = {
    "crop": 0.30,                 # square sensor crop side, fraction of sensor height
    "cx": 0.50,                   # crop centre, fraction of sensor width
    "cy": 0.50,                   # crop centre, fraction of sensor height
    "mode": "full",               # full-resolution sensor mode (never the binned fast mode)
    "max_size": 800,              # saved picture side (px)
    "max_exposure_us": 2500,      # longest exposure while the ball spins
    "target_brightness": 125,     # mean grey level wanted INSIDE the ball
    "ball_fill": 0.75,            # ball diameter / picture width after calibration
    "ball_radius_frac": None,     # measured ball radius / picture side (None until calibrated)
    "locked": {},                 # ExposureTime, AnalogueGain, ColourGains, LensPosition
    "calibrated_at": None,
}


def load_camera_config(path: Path = CAMERA_JSON) -> dict:
    cfg = dict(DEFAULTS)
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    return cfg


def save_camera_config(cfg: dict, path: Path = CAMERA_JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg)
    cfg["saved_at"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(cfg, indent=2))


def settings_match(live: dict, trained: dict | None, tol: float = 0.15) -> tuple[bool | None, str]:
    """Compare live camera settings with the ones recorded for the model's training data.

    Returns (match, message). match is None when the model has no recorded camera settings
    (e.g. it was trained on phone photos).
    """
    if not trained:
        return None, "model has no rig camera settings (not trained on rig pictures)"
    diffs = []
    for key in ("crop", "cx", "cy"):
        if key in trained and key in live and abs(float(trained[key]) - float(live[key])) > 0.01:
            diffs.append(f"{key} {live[key]} vs {trained[key]}")
    for key in ("ExposureTime", "AnalogueGain", "LensPosition"):
        a, b = live.get("locked", {}).get(key), trained.get("locked", {}).get(key)
        if a is not None and b is not None and abs(float(a) - float(b)) > tol * max(abs(float(b)), 1e-6):
            diffs.append(f"{key} {a} vs {b}")
    return (not diffs), ("matches training" if not diffs else "differs: " + ", ".join(diffs))
