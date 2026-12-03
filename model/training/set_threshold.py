#!/usr/bin/env python3
"""Set the model's decision threshold by hand (records who/why in the manifest).

    python3 training/set_threshold.py 24.5 --why "client accepts more re-checks to catch more defects"
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("value", type=float)
ap.add_argument("--model", default=str(MODEL_ROOT / "radial_padim_v5"))
ap.add_argument("--why", default="")
a = ap.parse_args()

p = Path(a.model) / "model_manifest.json"
m = json.loads(p.read_text())
m.setdefault("threshold_history", []).append(
    {"from": m["threshold"], "to": a.value, "method_before": m.get("threshold_method"),
     "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "why": a.why})
m["threshold"] = a.value
m["threshold_method"] = f"set by hand: {a.why or 'no reason given'}"
p.write_text(json.dumps(m, indent=2))
print(f"threshold -> {a.value} in {p}")
