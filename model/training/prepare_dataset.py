#!/usr/bin/env python3
"""Find the ball in every image, check its quality and save a wide crop for training.

    python3 training/prepare_dataset.py --good "path/Good ball" --defect "path/Good ball/Defect"

    # rig scans (one folder per scan, as written by the capture script):
    python3 training/prepare_dataset.py --good runs/20261201_101500 runs/20261201_101530 \
                                        --defect runs/20261201_102000

Folders are read NON-recursively: a "Defect" folder inside the good folder is never mixed in.
A folder that contains frames.csv is one scan: its pictures are kept together when splitting.
Loose photos are each their own group.

Writes (default data/):
    prepared/good/*.png, prepared/defect/*.png   wide crops, ball centred (WIDE_PAD x radius)
    index.csv                                    one row per image: class, group, ball, quality, included
    data_quality.csv                             only the excluded / flagged images, with the reason
    reports/dataset_sheet.jpg                    every prepared crop, labelled
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

MODEL_ROOT = Path(__file__).resolve().parents[1]
ROOT = MODEL_ROOT.parent
for _p in (ROOT, MODEL_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from thangaball import ballprep  # noqa: E402

WIDE_PAD = 1.7      # wide crop half-width in ball radii (room to rotate for augmentation)
WIDE_SIZE = 336     # -> ball radius 98.8 px in the wide crop
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS
                  and not p.name.startswith("sheet"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--good", nargs="+", required=True, help="folder(s) of GOOD ball images")
    ap.add_argument("--defect", nargs="*", default=[], help="folder(s) of DEFECT ball images (testing only)")
    ap.add_argument("--out", default=str(MODEL_ROOT / "data"))
    ap.add_argument("--min-brightness", type=float, default=40.0)
    ap.add_argument("--max-clipped-pct", type=float, default=5.0)
    a = ap.parse_args()

    out = Path(a.out)
    for cls in ("good", "defect"):
        (out / "prepared" / cls).mkdir(parents=True, exist_ok=True)
        for old in (out / "prepared" / cls).glob("*.png"):
            old.unlink()

    rows, tiles, cam_settings = [], [], []
    sources = [("good", Path(d)) for d in a.good] + [("defect", Path(d)) for d in a.defect]
    good_dirs = {Path(d).resolve() for d in a.good}
    for cls, folder in sources:
        if cls == "defect" and folder.resolve() in good_dirs:
            sys.exit(f"{folder} is listed as both good and defect")
        imgs = list_images(folder)
        is_scan = (folder / "frames.csv").exists()
        meta_p = folder / "metadata.json"
        if cls == "good" and meta_p.exists():
            cs = json.loads(meta_p.read_text()).get("camera_settings")
            if cs:
                cam_settings.append(cs)
        print(f"{cls:6s} {folder} : {len(imgs)} images{' (one scan)' if is_scan else ''}")
        for p in imgs:
            rgb = ballprep.load_rgb(p)
            ball = ballprep.find_ball(rgb, thorough=True)
            stem = f"{folder.name}__{p.stem}".replace(" ", "_")
            row = {"name": stem, "class": cls, "group": folder.name if is_scan else stem,
                   "source": f"{folder.name}/{p.name}", "width": rgb.shape[1], "height": rgb.shape[0]}
            reasons = []
            if ball is None:
                reasons.append("no ball found")
            else:
                h, w = rgb.shape[:2]
                if ball.x - ball.r < 0 or ball.y - ball.r < 0 or ball.x + ball.r > w or ball.y + ball.r > h:
                    reasons.append("ball touches the image edge")
                wide = ballprep.crop_to_ball(rgb, ball, WIDE_SIZE, WIDE_PAD)
                q = ballprep.ball_quality(ballprep.crop_to_ball(rgb, ball))
                row.update({"ball_x": round(ball.x, 1), "ball_y": round(ball.y, 1), "ball_r": round(ball.r, 1), **q})
                if q["brightness"] < a.min_brightness:
                    reasons.append(f"too dark ({q['brightness']})")
                if q["clipped_pct"] > a.max_clipped_pct:
                    reasons.append(f"overexposed ({q['clipped_pct']}% clipped)")
                cv2.imwrite(str(out / "prepared" / cls / f"{stem}.png"), cv2.cvtColor(wide, cv2.COLOR_RGB2BGR))
                tile = ballprep.crop_to_ball(rgb, ball).copy()
                ring = ballprep.ball_mask(tile.shape[0]).astype(np.uint8)
                tile[(cv2.dilate(ring, np.ones((3, 3))) - ring) > 0] = (255, 0, 0)
                col = (0, 200, 0) if cls == "good" else (230, 60, 60)
                if reasons:
                    col = (120, 120, 120)
                cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, 15), col, -1)
                cv2.putText(tile, f"{cls[0].upper()} {p.stem[:20]}{' EXCL' if reasons else ''}", (3, 11),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                tiles.append(tile)
            row["included"] = int(not reasons)
            row["reason"] = "; ".join(reasons)
            rows.append(row)
            print(f"   {'ok ' if not reasons else 'EXC'} {p.name}  {row['reason']}")

    fields = ["name", "class", "group", "included", "reason", "source", "width", "height",
              "ball_x", "ball_y", "ball_r", "brightness", "clipped_pct", "sharpness"]
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    with open(out / "data_quality.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "class", "reason", "source"])
        w.writeheader()
        for r in rows:
            if r["reason"]:
                w.writerow({k: r[k] for k in ("name", "class", "reason", "source")})

    # camera settings of the GOOD rig scans -> stored in the model manifest by train.py, so the
    # dashboard can warn when live settings differ from the training data
    cs_path = out / "camera_settings.json"
    if cam_settings:
        cs_path.write_text(json.dumps({"from_scans": len(cam_settings), "settings": cam_settings[0],
                                       "all": cam_settings}, indent=2))
    elif cs_path.exists():
        cs_path.unlink()

    if tiles:
        cols = 8
        n_rows = (len(tiles) + cols - 1) // cols
        sheet = np.full((n_rows * 224, cols * 224, 3), 30, np.uint8)
        for i, t in enumerate(tiles):
            r_, c_ = divmod(i, cols)
            sheet[r_ * 224:(r_ + 1) * 224, c_ * 224:(c_ + 1) * 224] = t
        (MODEL_ROOT / "evaluation").mkdir(exist_ok=True)
        cv2.imwrite(str(MODEL_ROOT / "evaluation" / "dataset_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

    n_good = sum(1 for r in rows if r["class"] == "good" and r["included"])
    n_def = sum(1 for r in rows if r["class"] == "defect" and r["included"])
    print(f"\nincluded: {n_good} good, {n_def} defect; excluded: {sum(1 for r in rows if not r['included'])}"
          f" (see {out / 'data_quality.csv'})")
    if n_good < 50:
        print(f"WARNING: only {n_good} good images. The model will be weak; 100+ good images from the rig "
              "camera are recommended.")


if __name__ == "__main__":
    main()
