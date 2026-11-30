#!/usr/bin/env python3
"""Prepare Anomalib-compatible dataset splits from labeled ThangaBalls sessions.

Critical guarantees:
  1. Splits strictly by physical ball ID (images from the same ball NEVER appear in
     both training and testing).
  2. Ignores 'unlabeled' sessions (never assumes capture == normal).
  3. Preserves original session files in dataset/sessions/ untouched.
  4. Saves splits.csv and manifest.json tracking ball_id, session_id, axis,
     ball_deg, frame_index, split, and ROI crop configuration.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.session_utils import (  # noqa: E402
    DATASET_DIR,
    DEFAULT_ROI_NORM,
    GT_DEFECT_DIR,
    SESSIONS_DIR,
    TEST_DEFECT_DIR,
    TEST_GOOD_DIR,
    TRAIN_GOOD_DIR,
    crop_image_with_roi,
    parse_frames_csv,
    read_session_metadata,
    utc_now_iso,
)


def clear_prepared_dirs() -> None:
    """Reset prepared Anomalib image folders without touching dataset/sessions/."""
    for folder in (TRAIN_GOOD_DIR, TEST_GOOD_DIR, TEST_DEFECT_DIR, GT_DEFECT_DIR):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)


def prepare_dataset(
    sessions_dir: Path = SESSIONS_DIR,
    test_ball_ratio: float = 0.25,
    min_test_normal_balls: int = 1,
    seed: int = 42,
    use_roi_crop: bool = True,
    roi_cx: float = DEFAULT_ROI_NORM["cx"],
    roi_cy: float = DEFAULT_ROI_NORM["cy"],
    roi_frac_h: float = DEFAULT_ROI_NORM["box_frac_h"],
    gt_masks_dir: Path | None = None,
) -> dict[str, Any]:
    """Build train/good, test/good, test/defect, ground_truth/defect split by physical ball."""
    if not sessions_dir.exists():
        raise FileNotFoundError(f"Sessions directory does not exist: {sessions_dir}")

    normal_by_ball: dict[str, list[Path]] = defaultdict(list)
    defect_by_ball: dict[str, list[Path]] = defaultdict(list)
    skipped_unlabeled: list[str] = []

    for entry in sorted(sessions_dir.iterdir()):
        if not entry.is_dir() or not (entry / "metadata.json").exists():
            continue
        meta = read_session_metadata(entry)
        label = meta.get("label", "unlabeled")
        ball_id = str(meta.get("ball_id", entry.name))
        if label == "normal":
            normal_by_ball[ball_id].append(entry)
        elif label == "defective":
            defect_by_ball[ball_id].append(entry)
        else:
            skipped_unlabeled.append(entry.name)

    overlap_balls = set(normal_by_ball) & set(defect_by_ball)
    if overlap_balls:
        raise ValueError(
            f"Physical ball ID(s) marked both normal and defective: {sorted(overlap_balls)}. "
            "Fix session labels before preparing dataset."
        )

    normal_balls = sorted(normal_by_ball.keys())
    defect_balls = sorted(defect_by_ball.keys())

    if not normal_balls:
        raise RuntimeError(
            "No sessions labeled 'normal' found in dataset/sessions/. "
            "Collect sessions and label them with dataset/label_session.py first."
        )

    rng = random.Random(seed)
    shuffled_normal = list(normal_balls)
    rng.shuffle(shuffled_normal)

    if len(shuffled_normal) == 1:
        n_test_normal = 0
        print("WARNING: Only 1 normal ball available; assigning it to train/good (no normal test ball).")
    else:
        n_test_normal = max(min_test_normal_balls, int(round(len(shuffled_normal) * test_ball_ratio)))
        n_test_normal = min(n_test_normal, len(shuffled_normal) - 1)

    test_normal_balls = sorted(shuffled_normal[:n_test_normal])
    train_normal_balls = sorted(shuffled_normal[n_test_normal:])

    assert set(train_normal_balls).isdisjoint(set(test_normal_balls)), "Ball leakage detected!"

    roi_cfg = {
        "enabled": bool(use_roi_crop),
        "cx": roi_cx,
        "cy": roi_cy,
        "box_frac_h": roi_frac_h,
    }

    clear_prepared_dirs()

    rows: list[dict[str, Any]] = []
    counts = {"train_good": 0, "test_good": 0, "test_defect": 0, "gt_masks": 0}

    def export_sessions(ball_ids: list[str], sessions_map: dict[str, list[Path]], split_name: str, dest_dir: Path) -> None:
        for b_id in ball_ids:
            for sess_dir in sessions_map[b_id]:
                meta = read_session_metadata(sess_dir)
                session_id = meta.get("session_id", sess_dir.name)
                frames = parse_frames_csv(sess_dir)
                for rec in frames:
                    src_img = sess_dir / rec.file
                    if not src_img.exists():
                        continue
                    out_name = f"{b_id}__{session_id}__{Path(rec.file).stem}.jpg"
                    dst_img = dest_dir / out_name

                    with Image.open(src_img) as im:
                        rgb = im.convert("RGB")
                        processed = crop_image_with_roi(rgb, roi_cfg)
                        processed.save(dst_img, quality=95)

                    gt_rel = ""
                    if split_name == "test_defect" and gt_masks_dir is not None:
                        cand_mask = gt_masks_dir / Path(rec.file).with_suffix(".png").name
                        if not cand_mask.exists():
                            cand_mask = gt_masks_dir / f"{Path(rec.file).stem}.png"
                        if cand_mask.exists():
                            dst_mask = GT_DEFECT_DIR / Path(out_name).with_suffix(".png").name
                            with Image.open(cand_mask) as m_im:
                                m_cropped = crop_image_with_roi(m_im.convert("L"), roi_cfg)
                                m_cropped.save(dst_mask)
                            gt_rel = str(dst_mask.relative_to(DATASET_DIR))
                            counts["gt_masks"] += 1

                    counts[split_name] += 1
                    rows.append(
                        {
                            "prepared_path": str(dst_img.relative_to(DATASET_DIR)),
                            "source_path": str(src_img),
                            "split": split_name,
                            "label": "normal" if split_name != "test_defect" else "defective",
                            "ball_id": b_id,
                            "session_id": session_id,
                            "frame_index": rec.index,
                            "axis": rec.axis,
                            "ball_deg": rec.ball_deg,
                            "light": rec.light or "",
                            "mask_path": gt_rel,
                        }
                    )

    export_sessions(train_normal_balls, normal_by_ball, "train_good", TRAIN_GOOD_DIR)
    export_sessions(test_normal_balls, normal_by_ball, "test_good", TEST_GOOD_DIR)
    export_sessions(defect_balls, defect_by_ball, "test_defect", TEST_DEFECT_DIR)

    splits_csv = DATASET_DIR / "splits.csv"
    with splits_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "prepared_path",
            "source_path",
            "split",
            "label",
            "ball_id",
            "session_id",
            "frame_index",
            "axis",
            "ball_deg",
            "light",
            "mask_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "created_at": utc_now_iso(),
        "seed": seed,
        "test_ball_ratio": test_ball_ratio,
        "roi": roi_cfg,
        "balls": {
            "train_normal": train_normal_balls,
            "test_normal": test_normal_balls,
            "test_defect": defect_balls,
        },
        "counts": counts,
        "skipped_unlabeled_sessions": skipped_unlabeled,
        "has_complete_gt_masks": counts["test_defect"] > 0 and counts["gt_masks"] == counts["test_defect"],
    }
    manifest_path = DATASET_DIR / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Dataset prepared successfully (split by physical ball ID):")
    print(f"  Train normal balls ({len(train_normal_balls)}): {train_normal_balls} -> {counts['train_good']} images")
    print(f"  Test normal balls  ({len(test_normal_balls)}): {test_normal_balls} -> {counts['test_good']} images")
    print(f"  Test defect balls  ({len(defect_balls)}): {defect_balls} -> {counts['test_defect']} images")
    if skipped_unlabeled:
        print(f"  Skipped unlabeled sessions ({len(skipped_unlabeled)}): {skipped_unlabeled}")
    print(f"  ROI crop enabled: {roi_cfg['enabled']} (cx={roi_cx}, cy={roi_cy}, box_frac_h={roi_frac_h})")
    print(f"  Manifest saved to: {manifest_path}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare ball-level train/test dataset for Anomalib PaDiM")
    ap.add_argument("--sessions-dir", default=str(SESSIONS_DIR))
    ap.add_argument("--test-ball-ratio", type=float, default=0.25, help="Fraction of normal balls for test/good")
    ap.add_argument("--min-test-normal-balls", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-roi-crop", action="store_true", help="Use full frame instead of ball ROI crop")
    ap.add_argument("--roi-cx", type=float, default=DEFAULT_ROI_NORM["cx"])
    ap.add_argument("--roi-cy", type=float, default=DEFAULT_ROI_NORM["cy"])
    ap.add_argument("--roi-frac-h", type=float, default=DEFAULT_ROI_NORM["box_frac_h"])
    ap.add_argument("--gt-masks-dir", default=None, help="Optional folder of defect ground-truth PNG masks")
    args = ap.parse_args()

    prepare_dataset(
        sessions_dir=Path(args.sessions_dir),
        test_ball_ratio=args.test_ball_ratio,
        min_test_normal_balls=args.min_test_normal_balls,
        seed=args.seed,
        use_roi_crop=not args.no_roi_crop,
        roi_cx=args.roi_cx,
        roi_cy=args.roi_cy,
        roi_frac_h=args.roi_frac_h,
        gt_masks_dir=Path(args.gt_masks_dir) if args.gt_masks_dir else None,
    )


if __name__ == "__main__":
    main()
