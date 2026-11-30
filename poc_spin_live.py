#!/usr/bin/env python3
"""ThangaBalls PoC rig - capture and inspection (Raspberry Pi 5 + Arduino UNO MUP_Rotor v4).

FIRST TIME ON A RIG (or after moving the camera)
    python3 poc_spin_live.py --calibrate      place a ball; centres it and sizes it (75 % of the picture)
    python3 poc_spin_live.py --flicker-test   checks the light is steady (still ball, 100 frames)
    python3 poc_spin_live.py --test           one picture: focus, brightness, ball position

EVERY DAY
    python3 poc_spin_live.py                  operator dashboard (default when a display is attached)

COMMAND LINE (no dashboard)
    python3 poc_spin_live.py --scan           one fast scan (X360 + Y360, a picture every 20 deg) -> runs/<time>/
    python3 poc_spin_live.py --scan --stop    stop-and-shoot cycle (slow, sharpest)
    python3 poc_spin_live.py --scan --inspect scan + verdict printed in the terminal

    Collect training data with --scan: put each scan of a GOOD ball in its own folder, then
    python3 training/prepare_dataset.py --good runs/<scan1> runs/<scan2> ... --defect runs/<defect scan> ...

TESTING WITHOUT THE RIG
    python3 poc_spin_live.py --sim-camera <folder of pictures> --no-rotor     dashboard on recorded pictures

Close the Arduino Serial Monitor and any other camera program (rpicam-hello) first.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from capture import rig  # noqa: E402
from thangaball import ballprep  # noqa: E402
from thangaball.config import load_camera_config, save_camera_config  # noqa: E402
from thangaball.detector import DEFAULT_MODEL_DIR  # noqa: E402


def draw_ball(a: np.ndarray, b: ballprep.Ball | None, path: Path, note: str = "") -> None:
    im = Image.fromarray(a).convert("RGB")
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.line((w / 2 - 15, h / 2, w / 2 + 15, h / 2), fill=(0, 200, 255), width=2)
    d.line((w / 2, h / 2 - 15, w / 2, h / 2 + 15), fill=(0, 200, 255), width=2)
    if b:
        d.ellipse((b.x - b.r, b.y - b.r, b.x + b.r, b.y + b.r), outline=(0, 220, 0), width=3)
    if note:
        d.rectangle((0, 0, w, 22), fill=(0, 0, 0))
        d.text((6, 5), note, fill=(255, 255, 255))
    im.save(path, quality=92)


def calibrate(args) -> None:
    cfg = load_camera_config()
    input("Place a GOOD ball in the nest, then press Enter... ")
    wide_cfg = dict(cfg, cx=0.5, cy=0.5)
    cam = rig.PiCamera(wide_cfg, args.camera_index, crop_override=1.0)
    try:
        cam._ensure_loop()
        a = cam._fresh(1.5)
    finally:
        cam.close()
    b = ballprep.find_ball(a, thorough=True)
    (ROOT / "config").mkdir(exist_ok=True)
    draw_ball(a, b, ROOT / "config" / "calibration_wide.jpg", "wide view: green = ball found")
    if b is None:
        sys.exit("No ball found in the wide view (config/calibration_wide.jpg). Check light and focus.")
    x0, y0, side, _ = cam.crop_box
    k = side / a.shape[1]
    sx, sy, sr = x0 + b.x * k, y0 + b.y * k, b.r * k
    full_w, full_h = cam.full
    fill = float(cfg.get("ball_fill", 0.75))
    new_side = 2 * sr / fill
    cfg.update(crop=round(new_side / full_h, 4), cx=round(sx / full_w, 4), cy=round(sy / full_h, 4))
    print(f"ball in sensor: centre ({sx:.0f}, {sy:.0f}) px, radius {sr:.0f} px -> crop {cfg['crop']}, "
          f"cx {cfg['cx']}, cy {cfg['cy']}")

    cam = rig.PiCamera(cfg, args.camera_index)
    try:
        cam._ensure_loop()
        a = cam._fresh(1.5)
    finally:
        cam.close()
    b = ballprep.find_ball(a, thorough=True)
    if b is None:
        sys.exit("Ball not found after re-framing; see config/calibration_wide.jpg")
    w = a.shape[1]
    off = np.hypot(b.x - w / 2, b.y - a.shape[0] / 2) / w
    cfg["ball_radius_frac"] = round(b.r / w, 4)
    cfg["calibrated_at"] = datetime.now().isoformat(timespec="seconds")
    save_camera_config(cfg)
    draw_ball(a, b, ROOT / "config" / "calibration_check.jpg",
              f"ball fill {2 * b.r / w:.0%}, offset from centre {off:.1%}")
    print(f"framed picture {w} px: ball diameter {2 * b.r / w:.0%} of the picture, centre offset {off:.1%}")
    print("saved config/camera.json and config/calibration_check.jpg - open the picture and check it.")
    if off > 0.05:
        print("WARNING: ball more than 5 % off centre. Re-run --calibrate.")


def open_camera(args, cfg):
    if args.sim_camera:
        return rig.SimCamera(args.sim_camera)
    try:
        return rig.PiCamera(cfg, args.camera_index)
    except Exception as e:                                             # noqa: BLE001
        sys.exit(f"Pi camera did not start: {e}\nClose rpicam-hello / other camera programs and try again.")


def run_test(cam) -> None:
    cam.setup()
    _, a = cam.frame_after(rig.now_ns())
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    patch, b = rig.ball_roi(a, cam.radius_frac)
    draw_ball(a, b, out / "test.jpg", f"ball sharpness {rig.sharpness(patch):.0f}  brightness {patch.mean():.0f}")
    print(f"{cam.name}\nsaved runs/test.jpg; ball sharpness {rig.sharpness(patch):.0f}, "
          f"ball brightness {patch.mean():.0f} / 255, settings {json.dumps(cam.settings()['locked'])}")


def run_scan(cam, args, cfg) -> None:
    rotor = rig.Rotor(args.port or rig.find_port())
    out = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    try:
        settings = cam.setup()
        if args.stop:
            pics, rows, cap_s = rig.stop_scan(rotor, cam, str(out), args.step)
        else:
            pics, rows, cap_s, _ = rig.fast_scan(rotor, cam, str(out), args.step, args.speed)
        rig.write_frames_csv(str(out), rows, settings)
        rig.contact_sheet([[str(out / p[4]) for p in pics if p[1] == ax] for ax in ("X", "Y")],
                          str(out / "sheet.jpg"))
        rig.slip_check(pics)
        meta = {"started_at": out.name, "mode": "stop" if args.stop else "fast", "step_deg": args.step,
                "pictures": len(pics), "expected": rig.expected_pictures(args.step),
                "capture_s": round(cap_s, 2), "camera_settings": settings, "ball_label": args.label}
        if args.inspect:
            from thangaball.detector import BallInspector
            insp = BallInspector(args.model)
            insp.set_expected_radius(cfg.get("ball_radius_frac"))
            res = [insp.inspect_frame(p[3], {"index": p[0], "axis": p[1], "ball_deg": p[2], "file": p[4]})
                   for p in pics]
            v = insp.ball_verdict(res, rig.expected_pictures(args.step))
            meta["verdict"] = v
            print(f"\nBALL: {v['verdict']}  {v['reason']}")
        (out / "metadata.json").write_text(json.dumps(meta, indent=2))
        print(f"{len(pics)} pictures in {cap_s:.1f} s -> {out}")
    finally:
        rotor.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true", help="centre and size the ball (writes config/camera.json)")
    ap.add_argument("--flicker-test", action="store_true", help="brightness stability of a still ball")
    ap.add_argument("--test", action="store_true", help="one picture with focus / brightness report")
    ap.add_argument("--scan", action="store_true", help="command-line scan, no dashboard")
    ap.add_argument("--stop", action="store_true", help="stop-and-shoot cycle instead of the fast scan")
    ap.add_argument("--inspect", action="store_true", help="with --scan: print the OK / REWORK verdict")
    ap.add_argument("--label", default="", help="with --scan: note stored in metadata.json (e.g. good_ball_03)")
    ap.add_argument("--step", type=float, default=20.0, help="ball degrees between pictures (default 20)")
    ap.add_argument("--speed", type=int, default=None, help="fast-scan step period in us (firmware default 1000)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--port", default=None, help="Arduino serial port (found automatically)")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--sim-camera", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--no-rotor", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-dashboard", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.step <= 90 or abs(360 / args.step - round(360 / args.step)) > 1e-6:
        sys.exit(f"--step {args.step}: use a spacing that divides 360 (10, 15, 20, 30, 45, 60, 90)")

    if args.calibrate:
        calibrate(args)
        return
    cfg = load_camera_config()
    if not cfg.get("calibrated_at") and not args.sim_camera:
        print("NOTE: camera framing not calibrated yet - run  python3 poc_spin_live.py --calibrate")
    cam = open_camera(args, cfg)
    try:
        if args.flicker_test:
            input("Place a ball in the nest (it must not move), then press Enter... ")
            cam.setup()
            rig.flicker_test(cam)
            return
        if args.test:
            run_test(cam)
            return
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
                           or os.environ.get("QT_QPA_PLATFORM"))
        if args.scan or args.no_dashboard or not has_display:
            run_scan(cam, args, cfg)
            return
        from dashboard.inspection_gui import launch
        sys.exit(launch(cam=cam, args=args, cfg=cfg))
    finally:
        cam.close()


if __name__ == "__main__":
    main()
