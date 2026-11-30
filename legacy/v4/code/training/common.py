"""Shared helpers for PaDiM + ResNet18 training, evaluation, and model manifests."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_dataset_manifest(dataset_dir: Path = DATASET_DIR) -> dict[str, Any]:
    """Load dataset/manifest.json if present."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found at {manifest_path}. Run dataset/prepare_dataset.py first."
        )
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_splits_csv(dataset_dir: Path = DATASET_DIR) -> list[dict[str, str]]:
    """Load dataset/splits.csv rows."""
    splits_path = dataset_dir / "splits.csv"
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Dataset splits.csv not found at {splits_path}. Run dataset/prepare_dataset.py first."
        )
    with splits_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_model_manifest(model_dir: Path) -> dict[str, Any]:
    """Load model_manifest.json from a trained model directory."""
    manifest_path = model_dir / "model_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: dict[str, Any]) -> Path:
    """Save dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path
