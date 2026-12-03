#!/usr/bin/env python3
"""Measure inspection speed on this machine (run it on the Pi).

    python3 tools/benchmark.py runs/<a scan folder>       # or any folder of pictures
"""
import glob
import os
import statistics
import sys
import time
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[1]
ROOT = MODEL_ROOT.parent
for _p in (ROOT, MODEL_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from thangaball import ballprep  # noqa: E402
from thangaball.config import load_camera_config  # noqa: E402
from thangaball.detector import BallInspector  # noqa: E402

folder = sys.argv[1] if len(sys.argv) > 1 else str(MODEL_ROOT / "data" / "prepared" / "good")
files = sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith((".jpg", ".png"))
               and not os.path.basename(f).startswith("sheet"))[:38]
if not files:
    sys.exit(f"no pictures in {folder}")
t = time.perf_counter()
insp = BallInspector()
insp.set_expected_radius(load_camera_config().get("ball_radius_frac"))
print(f"model load {time.perf_counter() - t:.2f} s")
imgs = [ballprep.load_rgb(f) for f in files]
insp.inspect_frame(imgs[0])                      # warm-up
lat, find = [], []
for a in imgs:
    t = time.perf_counter()
    ballprep.find_ball(a, r_range=insp.r_range)
    find.append((time.perf_counter() - t) * 1000)
    r = insp.inspect_frame(a)
    lat.append(r.latency_ms)
print(f"{len(imgs)} pictures ({imgs[0].shape[1]}x{imgs[0].shape[0]}): per picture median {statistics.median(lat):.0f} ms "
      f"(ball finding {statistics.median(find):.0f} ms), max {max(lat):.0f} ms; one ball of 38 pictures ~ "
      f"{statistics.median(lat) * 38 / 1000:.1f} s")
