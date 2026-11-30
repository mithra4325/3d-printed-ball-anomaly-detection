#!/usr/bin/env python3
"""PaDiM + ResNet18 inference and visualization for ThangaBalls.

Runs on Raspberry Pi 5 CPU via ONNX Runtime (preferred) or PyTorch checkpoint fallback.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.session_utils import crop_image_with_roi, utc_now_iso, view_group_for_frame  # noqa: E402
from training.common import load_model_manifest, save_json  # noqa: E402


@dataclass
class FramePrediction:
    """Single-frame anomaly detection result."""

    score: float
    threshold: float
    is_anomalous: bool
    prediction: str
    anomaly_map: np.ndarray
    roi_rgb: np.ndarray
    group_used: str
    latency_ms: float


class _HybridOnnxRunner:
    """ONNX Runtime ResNet18 embedder + NumPy/OpenCV Mahalanobis distance runner."""

    def __init__(self, backbone_onnx_path: Path, stats_path: Path, image_size: tuple[int, int], intra_op_threads: int = 4) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(backbone_onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        stats = np.load(str(stats_path))
        self.mean = np.asarray(stats["mean"], dtype=np.float32)  # (C, H*W)
        self.inv_cov = np.asarray(stats["inv_covariance"], dtype=np.float32)  # (H*W, C, C)
        self.image_size = image_size

    def __call__(self, tensor_nchw: np.ndarray) -> tuple[float, np.ndarray]:
        emb = self.session.run([self.output_name], {self.input_name: tensor_nchw})[0]
        b, c, h, w = emb.shape
        emb_flat = emb.reshape(b, c, h * w)
        delta = np.transpose(emb_flat - self.mean, (2, 0, 1))  # (H*W, B, C)
        dist_sq = np.sum(np.matmul(delta, self.inv_cov) * delta, axis=2).T  # (B, H*W)
        dist = np.sqrt(np.clip(dist_sq, 0.0, None)).reshape(h, w).astype(np.float32)
        up = cv2.resize(dist, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_LINEAR)
        amap = cv2.GaussianBlur(up, (33, 33), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT)
        score = float(np.max(amap))
        return score, amap


class _OnnxRunner:
    """ONNX Runtime CPU runner for exported Anomalib PaDiM model."""

    def __init__(self, onnx_path: Path, intra_op_threads: int = 4) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def __call__(self, tensor_nchw: np.ndarray) -> tuple[float, np.ndarray]:
        outputs = self.session.run(self.output_names, {self.input_name: tensor_nchw})
        out_map = dict(zip(self.output_names, outputs))
        amap = np.asarray(out_map["anomaly_map"], dtype=np.float32).squeeze()
        if "pred_score" in out_map:
            score = float(np.asarray(out_map["pred_score"]).squeeze().item())
        else:
            score = float(np.max(amap))
        return score, amap


class _TorchRunner:
    """PyTorch CPU runner for Anomalib PaDiM Lightning checkpoint."""

    def __init__(self, ckpt_path: Path) -> None:
        import torch
        from anomalib.models import Padim

        self.torch = torch
        self.model = Padim.load_from_checkpoint(str(ckpt_path), map_location="cpu")
        self.model.eval()

    def __call__(self, tensor_nchw: np.ndarray) -> tuple[float, np.ndarray]:
        with self.torch.no_grad():
            inp = self.torch.from_numpy(tensor_nchw)
            out = self.model(inp)
            amap = out.anomaly_map.squeeze().cpu().numpy().astype(np.float32)
            score = float(out.pred_score.squeeze().item()) if out.pred_score is not None else float(np.max(amap))
        return score, amap


class PadimAnomalyDetector:
    """Loads single or view-grouped PaDiM+ResNet18 models and performs CPU inference."""

    def __init__(
        self,
        model_dir: str | Path,
        backend: str = "auto",
        apply_roi_on_input: bool = True,
        threads: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.manifest = load_model_manifest(self.model_dir)
        self.view_mode: str = self.manifest.get("view_mode", "global")
        self.image_size: tuple[int, int] = tuple(self.manifest.get("image_size", [224, 224]))
        self.roi_cfg: dict[str, Any] = self.manifest.get("roi", {"enabled": False})
        self.apply_roi_on_input = apply_roi_on_input
        self.thresholds: dict[str, float] = {
            k: float(v) for k, v in self.manifest.get("thresholds", {}).items()
        }
        self.runners: dict[str, Any] = {}
        self.backend_name = ""

        groups = self.manifest.get("groups", {})
        if not groups:
            raise ValueError(f"No trained groups found in {self.model_dir / 'model_manifest.json'}")

        for g_name, g_info in groups.items():
            base_dir = self.model_dir / "weights" if g_name == "all" else self.model_dir / "groups" / g_name

            def _resolve_artifact(key: str, filename: str) -> Path | None:
                local_cand = base_dir / filename
                if local_cand.exists():
                    return local_cand
                raw = g_info.get(key)
                if not raw:
                    return None
                cand = Path(raw)
                if not cand.is_absolute() and (self.model_dir / cand).exists():
                    return self.model_dir / cand
                return cand

            onnx_p = _resolve_artifact("onnx_path", "model.onnx")
            b_onnx_p = _resolve_artifact("backbone_onnx_path", "backbone.onnx")
            stats_p = _resolve_artifact("stats_path", "padim_stats.npz")
            ckpt_p = _resolve_artifact("ckpt_path", "model.ckpt")

            has_hybrid = b_onnx_p is not None and b_onnx_p.exists() and stats_p is not None and stats_p.exists()
            has_full_onnx = onnx_p is not None and onnx_p.exists()
            want_onnx = backend in ("auto", "onnx")

            if want_onnx and has_hybrid:
                self.runners[g_name] = _HybridOnnxRunner(b_onnx_p, stats_p, self.image_size, intra_op_threads=threads)
                self.backend_name = "onnxruntime_hybrid"
            elif want_onnx and has_full_onnx:
                self.runners[g_name] = _OnnxRunner(onnx_p, intra_op_threads=threads)
                self.backend_name = "onnxruntime"
            elif backend == "onnx":
                raise FileNotFoundError(f"No ONNX model found for group '{g_name}' in {base_dir}")
            else:
                if ckpt_p is None or not ckpt_p.exists():
                    raise FileNotFoundError(f"Checkpoint not found for group '{g_name}': {ckpt_p}")
                self.runners[g_name] = _TorchRunner(ckpt_p)
                self.backend_name = "pytorch"

    def _select_group(self, group_key: str | None) -> str:
        if group_key and group_key in self.runners:
            return group_key
        if "all" in self.runners:
            return "all"
        return next(iter(self.runners.keys()))

    def _preprocess(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        rgb_pil = image.convert("RGB")
        if self.apply_roi_on_input:
            rgb_pil = crop_image_with_roi(rgb_pil, self.roi_cfg)
        resized = rgb_pil.resize((self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR)
        rgb_u8 = np.asarray(resized, dtype=np.uint8)
        arr = rgb_u8.astype(np.float32) / 255.0
        nchw = np.transpose(arr, (2, 0, 1))[None, ...].copy()
        return nchw, rgb_u8

    def predict_pil(
        self,
        image: Image.Image,
        axis: str = "X",
        ball_deg: float = 0.0,
        frame_index: int = 0,
        group_key: str | None = None,
    ) -> FramePrediction:
        """Run PaDiM inference on a PIL image and return score, heatmap, and prediction."""
        if group_key is None:
            group_key = view_group_for_frame(axis=axis, ball_deg=ball_deg, index=frame_index, mode=self.view_mode)
        resolved_group = self._select_group(group_key)
        runner = self.runners[resolved_group]

        nchw, rgb_u8 = self._preprocess(image)
        t0 = time.perf_counter()
        score, amap = runner(nchw)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        thresh = self.thresholds.get(resolved_group)
        if thresh is None and self.thresholds:
            thresh = float(np.mean(list(self.thresholds.values())))
        if thresh is None:
            raise RuntimeError("No calibrated or provisional threshold found in model_manifest.json")

        is_anom = bool(score >= thresh)
        return FramePrediction(
            score=score,
            threshold=thresh,
            is_anomalous=is_anom,
            prediction="DEFECTIVE" if is_anom else "NORMAL",
            anomaly_map=amap,
            roi_rgb=rgb_u8,
            group_used=resolved_group,
            latency_ms=latency_ms,
        )

    def predict_image(
        self,
        image_path: str | Path,
        axis: str = "X",
        ball_deg: float = 0.0,
        frame_index: int = 0,
        group_key: str | None = None,
    ) -> FramePrediction:
        with Image.open(image_path) as im:
            return self.predict_pil(im, axis=axis, ball_deg=ball_deg, frame_index=frame_index, group_key=group_key)


def render_visualization(
    pred: FramePrediction,
    title_prefix: str = "",
    alpha: float = 0.45,
) -> Image.Image:
    """Create a 3-panel visual report: Original | Anomaly Heatmap | Overlay + Prediction."""
    rgb = pred.roi_rgb
    h, w = rgb.shape[:2]

    amap = pred.anomaly_map
    if amap.shape != (h, w):
        amap = cv2.resize(amap, (w, h), interpolation=cv2.INTER_LINEAR)

    # Scale relative to [0, max(threshold * 1.5, amap.max())] for consistent visual contrast
    scale_max = max(float(pred.threshold) * 1.5, float(amap.max()), 1e-6)
    norm_u8 = np.clip((amap / scale_max) * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(rgb, 1.0 - alpha, heat_rgb, alpha, 0)

    # Highlight pixels exceeding threshold on overlay with red contour
    hot_mask = (amap >= pred.threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)

    header_h = 44
    panel_w = w * 3
    canvas = Image.new("RGB", (panel_w, h + header_h), (24, 24, 28))
    canvas.paste(Image.fromarray(rgb), (0, header_h))
    canvas.paste(Image.fromarray(heat_rgb), (w, header_h))
    canvas.paste(Image.fromarray(overlay), (w * 2, header_h))

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
        small_font = font

    badge_color = (200, 45, 45) if pred.is_anomalous else (36, 150, 75)
    draw.rectangle((0, 0, panel_w, header_h), fill=(20, 22, 26))
    draw.rectangle((8, 6, 138, header_h - 6), fill=badge_color)
    draw.text((16, 12), pred.prediction, fill=(255, 255, 255), font=font)

    info = f"{title_prefix}Score: {pred.score:.4f} | Thresh: {pred.threshold:.4f} | Group: {pred.group_used} | {pred.latency_ms:.1f} ms"
    draw.text((150, 14), info, fill=(235, 235, 235), font=small_font)

    # Panel captions
    for idx, cap in enumerate(("Input (ROI)", "Anomaly Heatmap", "Overlay + Contour")):
        draw.rectangle((idx * w, header_h, idx * w + 150, header_h + 20), fill=(0, 0, 0))
        draw.text((idx * w + 6, header_h + 3), cap, fill=(240, 240, 240), font=small_font)

    return canvas


def summarize_ball_inspection(
    frame_records: list[dict[str, Any]],
    min_anomalous_frames: int = 2,
    severe_score_factor: float = 1.5,
) -> dict[str, Any]:
    """Aggregate multi-view frame predictions into a robust ball-level decision.

    Avoids rejecting an entire ball from a single borderline noisy frame unless:
      1) At least `min_anomalous_frames` frames exceed the threshold, OR
      2) Any frame exceeds `severe_score_factor * threshold` (clear gross defect).
    """
    total = len(frame_records)
    anom_frames = [r for r in frame_records if r.get("is_anomalous")]
    normal_count = total - len(anom_frames)
    scores = [float(r["score"]) for r in frame_records] if total else [0.0]
    ratios = [float(r["score"]) / max(float(r["threshold"]), 1e-9) for r in frame_records] if total else [0.0]

    max_score = float(max(scores))
    max_ratio = float(max(ratios))
    has_severe_single = max_ratio >= severe_score_factor

    if total == 0:
        ball_decision = "INCOMPLETE"
        reason = "No frames inspected."
    elif len(anom_frames) >= min_anomalous_frames:
        ball_decision = "DEFECTIVE"
        reason = f"{len(anom_frames)} anomalous frames >= min_anomalous_frames ({min_anomalous_frames})."
    elif has_severe_single:
        ball_decision = "DEFECTIVE"
        reason = f"Severe anomaly detected (max score/threshold ratio {max_ratio:.2f} >= {severe_score_factor:.2f})."
    elif len(anom_frames) == 1:
        ball_decision = "NORMAL_WITH_WARNING"
        reason = (
            f"Single borderline anomalous frame (ratio {max_ratio:.2f} < {severe_score_factor:.2f}); "
            "not classified defective from 1 isolated frame alone."
        )
    else:
        ball_decision = "NORMAL"
        reason = "All inspected frames within normal threshold."

    return {
        "generated_at": utc_now_iso(),
        "total_images_inspected": total,
        "normal_predictions": normal_count,
        "anomalous_predictions": len(anom_frames),
        "highest_anomaly_score": round(max_score, 6),
        "mean_anomaly_score": round(float(np.mean(scores)), 6),
        "max_score_to_threshold_ratio": round(max_ratio, 4),
        "anomalous_images": [
            {
                "file": r.get("file"),
                "axis": r.get("axis"),
                "ball_deg": r.get("ball_deg"),
                "score": round(float(r["score"]), 6),
                "threshold": round(float(r["threshold"]), 6),
            }
            for r in anom_frames
        ],
        "final_ball_decision": ball_decision,
        "decision_reason": reason,
        "policy": {
            "min_anomalous_frames": min_anomalous_frames,
            "severe_score_factor": severe_score_factor,
        },
    }


def inspect_path(
    model_dir: Path,
    input_path: Path,
    out_dir: Path,
    backend: str = "auto",
    axis: str = "X",
    ball_deg: float = 0.0,
    no_roi_crop: bool = False,
) -> dict[str, Any]:
    """Run inference & visualization on a single image or a folder (session/run)."""
    detector = PadimAnomalyDetector(
        model_dir=model_dir,
        backend=backend,
        apply_roi_on_input=not no_roi_crop,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Collect images (read frames.csv if input_path is a capture folder)
    items: list[tuple[Path, str, float, int]] = []
    if input_path.is_file():
        items.append((input_path, axis, ball_deg, 0))
    elif (input_path / "frames.csv").exists():
        with (input_path / "frames.csv").open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                p = input_path / row["file"].strip()
                if p.exists():
                    items.append((p, row["axis"].strip(), float(row["ball_deg"]), int(row["index"])))
    else:
        for idx, p in enumerate(sorted(input_path.iterdir())):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                items.append((p, axis, ball_deg, idx))

    if not items:
        raise FileNotFoundError(f"No images found at {input_path}")

    records: list[dict[str, Any]] = []
    for img_p, ax_val, deg_val, frame_idx in items:
        pred = detector.predict_image(img_p, axis=ax_val, ball_deg=deg_val, frame_index=frame_idx)
        vis = render_visualization(pred, title_prefix=f"{ax_val} {deg_val:.1f}° | ")
        vis_path = vis_dir / f"{img_p.stem}_vis.jpg"
        vis.save(vis_path, quality=92)
        records.append(
            {
                "file": img_p.name,
                "axis": ax_val,
                "ball_deg": deg_val,
                "frame_index": frame_idx,
                "group": pred.group_used,
                "score": pred.score,
                "threshold": pred.threshold,
                "is_anomalous": pred.is_anomalous,
                "prediction": pred.prediction,
                "latency_ms": pred.latency_ms,
                "vis_file": str(vis_path.relative_to(out_dir)),
            }
        )

    summary = summarize_ball_inspection(records)
    summary["backend"] = detector.backend_name
    summary["model_tag"] = detector.manifest.get("tag")
    summary["input_path"] = str(input_path)
    save_json(out_dir / "inspection_report.json", summary)

    with (out_dir / "frame_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["file", "axis", "ball_deg", "frame_index", "group", "score", "threshold", "is_anomalous", "prediction", "latency_ms", "vis_file"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)

    print(f"Inspected {summary['total_images_inspected']} image(s) using {detector.backend_name}")
    print(f"Decision: {summary['final_ball_decision']} ({summary['decision_reason']})")
    print(f"Outputs saved to: {out_dir}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run PaDiM + ResNet18 inference and generate anomaly visualizations")
    ap.add_argument("--model-dir", required=True, help="Trained model folder under models/")
    ap.add_argument("--input", required=True, help="Image path or capture run directory")
    ap.add_argument("--out-dir", default="results/inference_output")
    ap.add_argument("--backend", choices=("auto", "onnx", "torch"), default="auto")
    ap.add_argument("--axis", default="X")
    ap.add_argument("--deg", type=float, default=0.0)
    ap.add_argument("--no-roi-crop", action="store_true")
    args = ap.parse_args()

    inspect_path(
        model_dir=Path(args.model_dir),
        input_path=Path(args.input),
        out_dir=Path(args.out_dir),
        backend=args.backend,
        axis=args.axis,
        ball_deg=args.deg,
        no_roi_crop=args.no_roi_crop,
    )


if __name__ == "__main__":
    main()
