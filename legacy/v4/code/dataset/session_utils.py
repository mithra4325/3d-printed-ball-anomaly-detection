"""Shared utilities for ThangaBalls capture sessions, ROI cropping, and metadata."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
SESSIONS_DIR = DATASET_DIR / "sessions"
TRAIN_GOOD_DIR = DATASET_DIR / "train" / "good"
TEST_GOOD_DIR = DATASET_DIR / "test" / "good"
TEST_DEFECT_DIR = DATASET_DIR / "test" / "defect"
GT_DEFECT_DIR = DATASET_DIR / "ground_truth" / "defect"

VALID_LABELS = ("unlabeled", "normal", "defective")

# Default ball ROI in normalized (0..1) coordinates for poc_spin_live.py (1536x864, zoom=3.0).
# Measured on good_ball_01_20261126_112643: centered on ball under current dome rig.
DEFAULT_ROI_NORM = {
    "enabled": True,
    "cx": 0.507,
    "cy": 0.715,
    "box_frac_h": 0.52,
}


@dataclass(frozen=True)
class FrameRecord:
    """Metadata for a single captured frame within a ball inspection session."""

    index: int
    axis: str
    ball_deg: float
    file: str
    t_s: float | None = None
    light: str | None = None


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_session_metadata(session_dir: Path) -> dict[str, Any]:
    """Load metadata.json from a capture session directory."""
    meta_path = session_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Session metadata not found: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_session_metadata(session_dir: Path, metadata: dict[str, Any]) -> Path:
    """Write metadata.json atomically to a capture session directory."""
    meta_path = session_dir / "metadata.json"
    tmp_path = session_dir / "metadata.json.tmp"
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    tmp_path.replace(meta_path)
    return meta_path


def parse_frames_csv(session_dir: Path) -> list[FrameRecord]:
    """Parse frames.csv from either poc_spin_live.py or mup_capture.py format."""
    csv_path = session_dir / "frames.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"frames.csv not found in {session_dir}")

    records: list[FrameRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_raw = row.get("t_s")
            records.append(
                FrameRecord(
                    index=int(row["index"]),
                    axis=row["axis"].strip(),
                    ball_deg=float(row["ball_deg"]),
                    file=row["file"].strip(),
                    t_s=float(t_raw) if t_raw not in (None, "") else None,
                    light=row.get("light", "").strip() or None,
                )
            )
    return records


def list_sessions(sessions_root: Path = SESSIONS_DIR) -> list[dict[str, Any]]:
    """Return metadata summaries for all sessions under sessions_root."""
    if not sessions_root.exists():
        return []
    summaries: list[dict[str, Any]] = []
    for entry in sorted(sessions_root.iterdir()):
        if not entry.is_dir():
            continue
        meta_path = entry / "metadata.json"
        if meta_path.exists():
            meta = read_session_metadata(entry)
            meta["_path"] = str(entry)
            summaries.append(meta)
    return summaries


def compute_roi_box(width: int, height: int, roi_cfg: dict[str, Any] | None) -> tuple[int, int, int, int] | None:
    """Compute pixel crop box (x1, y1, x2, y2) from normalized ROI config, or None if disabled."""
    if not roi_cfg or not roi_cfg.get("enabled", False):
        return None
    if "pixel_box" in roi_cfg and roi_cfg["pixel_box"] is not None:
        x1, y1, x2, y2 = [int(v) for v in roi_cfg["pixel_box"]]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width))
        y2 = max(y1 + 1, min(y2, height))
        return (x1, y1, x2, y2)

    cx = float(roi_cfg.get("cx", 0.5))
    cy = float(roi_cfg.get("cy", 0.5))
    box_frac_h = float(roi_cfg.get("box_frac_h", 0.54))
    side = max(32, min(width, height, int(round(height * box_frac_h))))
    x1 = int(round(cx * width - side / 2.0))
    y1 = int(round(cy * height - side / 2.0))
    x1 = max(0, min(x1, width - side))
    y1 = max(0, min(y1, height - side))
    return (x1, y1, x1 + side, y1 + side)


def crop_image_with_roi(image: Image.Image, roi_cfg: dict[str, Any] | None) -> Image.Image:
    """Apply ROI crop to a PIL image when enabled; otherwise return original copy."""
    box = compute_roi_box(image.width, image.height, roi_cfg)
    if box is None:
        return image
    return image.crop(box)


def view_group_for_frame(axis: str, ball_deg: float, index: int, mode: str = "axis") -> str:
    """Map frame orientation metadata to a view group key for rotation-variability analysis.

    Modes:
        - "global": single group "all"
        - "axis": group by rotation axis ("X", "Y")
        - "pass": distinguish X pass 1 (frames < 37), Y pass, and X pass 2
        - "sector": group by axis and 90-degree angle quadrant (e.g. X_000, Y_090)
    """
    axis_clean = axis.strip().upper()
    if mode == "global":
        return "all"
    if mode == "axis":
        return axis_clean
    if mode == "pass":
        if axis_clean == "Y":
            return "Y"
        return "X_pass1" if index <= 36 else "X_pass2"
    if mode == "sector":
        quadrant = int((ball_deg % 360.0) // 90.0) * 90
        return f"{axis_clean}_{quadrant:03d}"
    raise ValueError(f"Unknown view grouping mode: {mode}")
