#!/usr/bin/env python3
"""Inspect, import, and explicitly label ThangaBalls capture sessions.

Allows operators to:
  1. List all capture sessions and their current label/ball_id/frame_count.
  2. Import an existing runs/<timestamp>/ directory into dataset/sessions/
     (copying originals untouched) with an explicit ball_id and optional label.
  3. Mark an entire capture session as 'normal', 'defective', or 'unlabeled'.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.session_utils import (  # noqa: E402
    SESSIONS_DIR,
    VALID_LABELS,
    list_sessions,
    parse_frames_csv,
    read_session_metadata,
    utc_now_iso,
    write_session_metadata,
)


def cmd_list(sessions_root: Path) -> None:
    sessions = list_sessions(sessions_root)
    if not sessions:
        print(f"No sessions found in {sessions_root}")
        return
    print(f"{'SESSION_ID':<32} {'BALL_ID':<14} {'LABEL':<11} {'FRAMES':>6}  NOTES")
    print("-" * 86)
    for meta in sessions:
        print(
            f"{meta.get('session_id', '?'):<32} "
            f"{meta.get('ball_id', '?'):<14} "
            f"{meta.get('label', 'unlabeled'):<11} "
            f"{int(meta.get('frame_count', 0)):>6}  "
            f"{meta.get('notes', '')}"
        )


def cmd_label(session_ref: str, label: str, ball_id: str | None, notes: str | None, sessions_root: Path) -> None:
    session_dir = Path(session_ref)
    if not session_dir.exists():
        session_dir = sessions_root / session_ref
    if not session_dir.exists():
        raise FileNotFoundError(f"Session directory not found: {session_ref}")

    meta = read_session_metadata(session_dir)
    meta["label"] = label
    meta["labeled_by_user"] = label != "unlabeled"
    meta["labeled_at"] = utc_now_iso() if label != "unlabeled" else None
    if ball_id:
        meta["ball_id"] = ball_id.strip()
    if notes is not None:
        meta["notes"] = notes
    write_session_metadata(session_dir, meta)
    print(f"Updated {session_dir.name}: ball_id={meta['ball_id']}, label={meta['label']}")


def cmd_import_run(
    run_dir_str: str,
    ball_id: str,
    label: str,
    notes: str,
    sessions_root: Path,
) -> Path:
    run_dir = Path(run_dir_str).resolve()
    if not run_dir.exists() or not (run_dir / "frames.csv").exists():
        raise FileNotFoundError(f"Run directory must exist and contain frames.csv: {run_dir}")

    ball_clean = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in ball_id.strip())
    session_id = f"{ball_clean}_{run_dir.name}"
    dest_dir = sessions_root / session_id
    if dest_dir.exists():
        raise FileExistsError(f"Target session already exists: {dest_dir}")

    shutil.copytree(run_dir, dest_dir)
    frames = parse_frames_csv(dest_dir)
    img_size = None
    if frames:
        first_img = dest_dir / frames[0].file
        if first_img.exists():
            with Image.open(first_img) as im:
                img_size = [im.width, im.height]

    metadata = {
        "session_id": session_id,
        "ball_id": ball_clean,
        "label": label,
        "labeled_by_user": label != "unlabeled",
        "notes": notes,
        "created_at": utc_now_iso(),
        "labeled_at": utc_now_iso() if label != "unlabeled" else None,
        "capture_script": f"imported_from:{run_dir}",
        "capture_completed": True,
        "capture_error": None,
        "hardware": {
            "image_size": img_size,
        },
        "frame_count": len(frames),
    }
    write_session_metadata(dest_dir, metadata)
    print(f"Imported {run_dir.name} -> {dest_dir} (ball_id={ball_clean}, label={label}, frames={len(frames)})")
    return dest_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect, import, and label ThangaBalls sessions")
    ap.add_argument("--sessions-dir", default=str(SESSIONS_DIR))
    ap.add_argument("--list", action="store_true", help="List all recorded sessions")
    ap.add_argument("--session", help="Session ID or path to update")
    ap.add_argument("--import-run", help="Import an existing runs/<timestamp> folder into dataset/sessions/")
    ap.add_argument("--ball-id", help="Physical ball ID (required for --import-run, optional for --session)")
    ap.add_argument("--label", choices=VALID_LABELS, default="unlabeled", help="Session label")
    ap.add_argument("--notes", default=None, help="Optional notes")
    args = ap.parse_args()

    sessions_root = Path(args.sessions_dir)
    sessions_root.mkdir(parents=True, exist_ok=True)

    if args.import_run:
        if not args.ball_id:
            ap.error("--ball-id is required when using --import-run")
        cmd_import_run(args.import_run, args.ball_id, args.label, args.notes or "", sessions_root)
    elif args.session:
        cmd_label(args.session, args.label, args.ball_id, args.notes, sessions_root)
    else:
        cmd_list(sessions_root)


if __name__ == "__main__":
    main()
