#!/usr/bin/env python3
"""Train the radial PaDiM model FROM SCRATCH on the good balls in data/index.csv.

    python3 training/prepare_dataset.py --good ... --defect ...     (first)
    python3 training/train.py                                       (this)
    python3 training/evaluate.py                                    (then)

What it does
1. Loads the wide crops of the included GOOD images (defect images are never used here).
2. Augments each one: rotations (default every 30 deg) and a mirror image. A ball can face any
   way, so a rotated good ball is still a good ball.
3. Leave-one-group-out: for every group (one photo, or one rig scan) it fits the model on all the
   OTHER groups and scores this group's un-augmented pictures. These held-out scores are what a
   new good ball would get, so the threshold is set from them, never from training scores.
4. Fits the final model on all good groups and saves models/<name>/.

Nothing from any earlier model is loaded. The only pretrained part is the ImageNet ResNet18
feature extractor in models/backbone/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

MODEL_ROOT = Path(__file__).resolve().parents[1]
ROOT = MODEL_ROOT.parent
for _p in (ROOT, MODEL_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from thangaball import ballprep  # noqa: E402
from thangaball.features import DEFAULT_BACKBONE, FeatureExtractor  # noqa: E402
from thangaball.radial_padim import Accumulator, RadialPadim  # noqa: E402
from training.prepare_dataset import WIDE_PAD, WIDE_SIZE  # noqa: E402

WIDE_BALL = ballprep.Ball(WIDE_SIZE / 2, WIDE_SIZE / 2, WIDE_SIZE / (2 * WIDE_PAD))


def read_index(data_dir: Path) -> list[dict]:
    with open(data_dir / "index.csv") as f:
        return list(csv.DictReader(f))


def load_wide(data_dir: Path, row: dict) -> np.ndarray:
    p = data_dir / "prepared" / row["class"] / f"{row['name']}.png"
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def augmented_crops(wide: np.ndarray, rotations: int, flip: bool, colour_norm: bool = True) -> list[np.ndarray]:
    out = []
    for k in range(rotations):
        for fl in ((False, True) if flip else (False,)):
            out.append(ballprep.model_input(wide, WIDE_BALL, colour_norm, angle_deg=360.0 * k / rotations, flip=fl))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(MODEL_ROOT / "data"))
    ap.add_argument("--name", default="radial_padim_v5")
    ap.add_argument("--rings", type=int, default=6)
    ap.add_argument("--sectors", type=int, default=1,
                    help="angular sectors per ring (1 for photos taken any way round; 4-8 for the rig, "
                         "where the light always comes from the same side)")
    ap.add_argument("--rotations", type=int, default=12, help="augmented rotations per image")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--margin", type=float, default=1.10, help="threshold = max held-out good score x margin")
    ap.add_argument("--no-colour-norm", action="store_true",
                    help="do not normalise colour/brightness of each crop (on by default)")
    ap.add_argument("--eps", type=float, default=0.01, help="covariance regularisation")
    ap.add_argument("--source-note", default="", help="where the training images came from (stored in manifest)")
    a = ap.parse_args()

    data = Path(a.data)
    rows = [r for r in read_index(data) if r["class"] == "good" and r["included"] == "1"]
    if len(rows) < 3:
        sys.exit("need at least 3 included good images")
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    print(f"good images: {len(rows)} in {len(groups)} groups")

    fx = FeatureExtractor(DEFAULT_BACKBONE)
    grid = ballprep.SIZE // ballprep.STRIDE
    ids = ballprep.region_ids(grid, a.rings, a.sectors)
    n_regions = a.rings * a.sectors
    dim = None

    t0 = time.time()
    group_acc: dict[str, Accumulator] = {}
    base_feats: dict[str, list[np.ndarray]] = {}
    for gname, grows in groups.items():
        for r in grows:
            wide = load_wide(data, r)
            crops = augmented_crops(wide, a.rotations, not a.no_flip, not a.no_colour_norm)
            feats = fx(crops)
            if dim is None:
                dim = feats.shape[1]
            acc = group_acc.setdefault(gname, Accumulator(n_regions, dim))
            for f in feats:
                acc.add(f, ids)
            base_feats.setdefault(gname, []).append(feats[0])     # angle 0, no flip = the real picture
        print(f"  features {gname}: {len(grows)} image(s) x {len(crops)} views")
    total = Accumulator(n_regions, dim)
    for acc in group_acc.values():
        total += acc
    print(f"features done in {time.time() - t0:.1f} s; patches per region: {total.count.astype(int).tolist()}")

    # leave-one-group-out held-out scores
    held = []
    kw = dict(n_rings=a.rings, n_sectors=a.sectors, grid=grid, eps=a.eps)
    for gname in groups:
        acc = total.copy()
        acc -= group_acc[gname]
        model = RadialPadim.from_accumulator(acc, **kw)
        for r, f in zip(groups[gname], base_feats[gname]):
            s, _ = model.score(f)
            held.append({"name": r["name"], "group": gname, "heldout_score": round(s, 4)})
    scores = np.array([h["heldout_score"] for h in held])
    threshold = float(scores.max() * a.margin)
    print(f"held-out good scores: min {scores.min():.2f}  median {np.median(scores):.2f}  "
          f"max {scores.max():.2f}  -> threshold {threshold:.2f} (max x {a.margin})")

    # final model on all good groups
    final = RadialPadim.from_accumulator(total, **kw)
    out = MODEL_ROOT / a.name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*"):
        if old.is_file():
            old.unlink()
    final.save(out / "padim_stats.npz")
    train_scores = [final.score(f)[0] for g in base_feats.values() for f in g]

    with open(out / "heldout_good_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "group", "heldout_score"])
        w.writeheader()
        w.writerows(held)

    backbone_rel = Path("../backbone") / DEFAULT_BACKBONE.name
    manifest = {
        "name": a.name,
        "algorithm": "radial PaDiM (one Gaussian per ring/sector around the ball centre)",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_from_scratch": True,
        "backbone": str(backbone_rel),
        "backbone_info": fx.info.get("weights", ""),
        "stats_file": "padim_stats.npz",
        "stats_sha256": hashlib.sha256((out / "padim_stats.npz").read_bytes()).hexdigest(),
        "input_size": ballprep.SIZE,
        "crop_pad": ballprep.PAD,
        "mask_frac": ballprep.MASK_FRAC,
        "colour_norm": not a.no_colour_norm,
        "rings": a.rings,
        "sectors": a.sectors,
        "augmentation": {"rotations": a.rotations, "flip": not a.no_flip},
        "covariance_eps": a.eps,
        "training_data": {
            "good_images": len(rows),
            "good_groups": len(groups),
            "source_note": a.source_note,
            "camera_settings": (json.loads((data / "camera_settings.json").read_text())["settings"]
                                if (data / "camera_settings.json").exists() else None),
        },
        "threshold": round(threshold, 4),
        "threshold_method": f"max of {len(held)} leave-one-group-out held-out good scores x {a.margin}",
        "heldout_good_scores": {"min": round(float(scores.min()), 4), "median": round(float(np.median(scores)), 4),
                                "max": round(float(scores.max()), 4), "n": len(held)},
        "training_image_scores_for_reference_only": {"max": round(float(max(train_scores)), 4)},
        "decision": {"min_frames_over_threshold": 2, "severe_factor": 1.5,
                     "rule": "REWORK if >=2 pictures over threshold, or 1 picture >= 1.5 x threshold, "
                             "or any picture without a ball, or pictures missing"},
    }
    (out / "model_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"saved model to {out}")


if __name__ == "__main__":
    main()
