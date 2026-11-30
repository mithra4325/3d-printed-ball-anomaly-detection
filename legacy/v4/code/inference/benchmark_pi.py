#!/usr/bin/env python3
"""Benchmark PaDiM + ResNet18 CPU latency and RSS memory on Raspberry Pi 5."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import psutil
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.anomaly_detector import PadimAnomalyDetector  # noqa: E402
from training.common import save_json  # noqa: E402


def benchmark(
    model_dir: Path,
    image_path: Path,
    backend: str,
    runs: int = 30,
    warmup: int = 5,
    threads: int = 4,
    out_json: Path | None = None,
) -> dict:
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    t_load0 = time.perf_counter()
    detector = PadimAnomalyDetector(model_dir=model_dir, backend=backend, threads=threads)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    rss_after_load_mb = proc.memory_info().rss / (1024 * 1024)

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")

    for _ in range(warmup):
        detector.predict_pil(rgb)

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        detector.predict_pil(rgb)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    rss_after_infer_mb = proc.memory_info().rss / (1024 * 1024)
    report = {
        "backend": detector.backend_name,
        "model_dir": str(model_dir),
        "image_size": list(detector.image_size),
        "threads": threads,
        "warmup_runs": warmup,
        "timed_runs": runs,
        "load_time_ms": round(load_ms, 2),
        "mean_latency_ms": round(statistics.mean(latencies_ms), 2),
        "median_latency_ms": round(statistics.median(latencies_ms), 2),
        "p95_latency_ms": round(sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))], 2),
        "min_latency_ms": round(min(latencies_ms), 2),
        "max_latency_ms": round(max(latencies_ms), 2),
        "est_120_frames_infer_s": round(statistics.mean(latencies_ms) * 120.0 / 1000.0, 2),
        "rss_before_mb": round(rss_before_mb, 1),
        "rss_after_load_mb": round(rss_after_load_mb, 1),
        "rss_after_infer_mb": round(rss_after_infer_mb, 1),
    }

    print(json.dumps(report, indent=2))
    if out_json:
        save_json(out_json, report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark PaDiM inference on Raspberry Pi 5")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--backend", choices=("auto", "onnx", "torch"), default="auto")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    benchmark(
        model_dir=Path(args.model_dir),
        image_path=Path(args.image),
        backend=args.backend,
        runs=args.runs,
        warmup=args.warmup,
        threads=args.threads,
        out_json=Path(args.out_json) if args.out_json else None,
    )


if __name__ == "__main__":
    main()
