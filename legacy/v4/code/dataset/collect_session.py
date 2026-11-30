#!/usr/bin/env python3
"""Collect a labeled or unlabeled physical-ball capture session for ThangaBalls.

Wraps the existing poc_spin_live.py hardware workflow while enforcing:
  - One directory per physical ball capture session under dataset/sessions/
  - Explicit ball ID tracking (--ball-id)
  - Explicit session metadata (metadata.json) preserving camera/motor settings
  - No automatic "normal" classification upon capture success (defaults to "unlabeled")
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.session_utils import (  # noqa: E402
    SESSIONS_DIR,
    VALID_LABELS,
    parse_frames_csv,
    utc_now_iso,
    write_session_metadata,
)


def sanitize_ball_id(ball_id: str) -> str:
    """Keep ball identifiers filesystem-safe and deterministic."""
    cleaned = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in ball_id.strip())
    if not cleaned:
        raise ValueError("ball_id must contain at least one alphanumeric character")
    return cleaned


def run_collection(args: argparse.Namespace) -> Path:
    """Run hardware capture into a tracked session directory and write metadata.json."""
    # Import poc_spin_live lazily so --help works even without camera/serial attached.
    import poc_spin_live

    ball_id = sanitize_ball_id(args.ball_id)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"{ball_id}_{timestamp}"
    session_dir = Path(args.sessions_dir) / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    uno = poc_spin_live.Uno(args.port or poc_spin_live.find_port())
    cam, size = poc_spin_live.make_camera(args)

    capture_ok = False
    error_msg = None
    try:
        # Use relative path when possible so Picamera2 FfmpegOutput is unaffected by spaces in parent dirs.
        try:
            out_arg = str(session_dir.relative_to(Path.cwd()))
        except ValueError:
            out_arg = str(session_dir)
        poc_spin_live.run_cycle(cam, size, uno, out_arg, args)
        capture_ok = True
    except KeyboardInterrupt:
        print("\nCapture interrupted by user.")
        uno.send("!")
        error_msg = "KeyboardInterrupt"
    except Exception as exc:  # noqa: BLE001
        error_msg = str(exc)
        raise
    finally:
        try:
            cam.stop_encoder()
        except Exception:  # noqa: BLE001
            pass
        try:
            cam.stop()
            cam.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            uno.s.close()
        except Exception:  # noqa: BLE001
            pass

        frames_count = 0
        if (session_dir / "frames.csv").exists():
            try:
                frames_count = len(parse_frames_csv(session_dir))
            except Exception:  # noqa: BLE001
                frames_count = 0

        # IMPORTANT: Do NOT automatically label a session as "normal" merely because
        # capture succeeded. Default stays "unlabeled" unless user explicitly passed --label.
        metadata = {
            "session_id": session_id,
            "ball_id": ball_id,
            "label": args.label,
            "labeled_by_user": args.label != "unlabeled",
            "notes": args.notes,
            "created_at": utc_now_iso(),
            "labeled_at": utc_now_iso() if args.label != "unlabeled" else None,
            "capture_script": "dataset/collect_session.py",
            "capture_completed": capture_ok,
            "capture_error": error_msg,
            "hardware": {
                "port": args.port or "auto",
                "step_deg": args.step,
                "cycle_mode": "G" if args.quick else "F",
                "zoom": args.zoom,
                "cx": args.cx,
                "cy": args.cy,
                "fps": args.fps,
                "settle_s": args.settle,
                "image_size": [size[0], size[1]],
            },
            "frame_count": frames_count,
        }
        write_session_metadata(session_dir, metadata)
        print(f"\nSession saved: {session_dir}")
        print(f"Label status : {args.label} (frames recorded: {frames_count})")
        if args.label == "unlabeled":
            print(
                "Next step    : Inspect the frames/sheet.jpg and mark this session via:\n"
                f"  python3 dataset/label_session.py --session {session_id} --label normal|defective"
            )

    return session_dir


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ThangaBalls tracked dataset session collector")
    ap.add_argument("--ball-id", required=True, help="Physical ball identifier (e.g. ball_001)")
    ap.add_argument(
        "--label",
        choices=VALID_LABELS,
        default="unlabeled",
        help="Explicit session label; defaults to 'unlabeled' (never auto-marked normal)",
    )
    ap.add_argument("--notes", default="", help="Optional inspection notes for this ball")
    ap.add_argument("--sessions-dir", default=str(SESSIONS_DIR), help="Directory for raw ball sessions")
    ap.add_argument("--quick", action="store_true", help="X360 -> Y360 instead of X360 -> Y450 -> X360")
    ap.add_argument("--step", type=float, default=10.0, help="Ball degrees between stops (default 10)")
    ap.add_argument("--zoom", type=float, default=3.0, help="Digital zoom, 1 = whole view (default 3)")
    ap.add_argument("--cx", type=float, default=0.5, help="Ball X position in full view, 0..1")
    ap.add_argument("--cy", type=float, default=0.5, help="Ball Y position in full view, 0..1")
    ap.add_argument("--fps", type=float, default=14.0, help="Camera frame rate")
    ap.add_argument("--settle", type=float, default=0.1, help="Extra settle delay in seconds before still")
    ap.add_argument("--window-w", type=int, default=960, help="Preview window width in pixels")
    ap.add_argument("--no-preview", action="store_true", help="Disable live preview window")
    ap.add_argument("--camera-index", type=int, default=0, help="Picamera2 camera index")
    ap.add_argument("--port", default=None, help="Arduino serial port (auto-detected if omitted)")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    run_collection(args)


if __name__ == "__main__":
    main()
