"""Live inspection: frame -> score, ball -> OK / REWORK.

    insp = BallInspector("models/radial_padim_v5")
    res = insp.inspect_frame(rgb)                 # one picture
    verdict = insp.ball_verdict([res1, res2, ...])  # one ball (all its pictures)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import ballprep
from .features import FeatureExtractor
from .radial_padim import RadialPadim

MODEL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = MODEL_ROOT / "radial_padim_v5"


@dataclass
class FrameResult:
    status: str                    # "OK", "DEFECT" or "NO_BALL"
    score: float
    threshold: float
    ratio: float                   # score / threshold
    latency_ms: float
    ball: ballprep.Ball | None = None
    crop: np.ndarray | None = None          # prepared 224 x 224 RGB crop
    amap: np.ndarray | None = None          # anomaly map, same size as the crop
    hot_xy: tuple[int, int] | None = None   # hottest point in the crop
    suspected: str = ""                     # suspected defect type ("" if OK)
    quality: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)   # axis, ball_deg, index, file ... (caller fills)

    def as_row(self) -> dict:
        row = {"status": self.status, "score": round(self.score, 3), "threshold": round(self.threshold, 3),
               "ratio": round(self.ratio, 3), "suspected": self.suspected,
               "latency_ms": round(self.latency_ms, 1)}
        row.update(self.meta)
        if self.ball:
            row.update({"ball_x": round(self.ball.x, 1), "ball_y": round(self.ball.y, 1),
                        "ball_r": round(self.ball.r, 1)})
        row.update(self.quality)
        return row


def full_ball_amap(amap: np.ndarray, mask_frac: float = ballprep.MASK_FRAC,
                   pad: float = ballprep.PAD) -> np.ndarray:
    """Extend the inner-disc anomaly map radially to cover the full ball (radius <= 1.0) for display.

    Inner pixels (radius <= mask_frac * 0.95) are untouched so defect contours and hot_xy stay exact;
    the outer rim (up to 1.0) inherits the smoothed boundary level instead of leaving an uncovered ring.
    """
    h, w = amap.shape[:2]
    if mask_frac >= 1.0:
        out = amap.copy()
        out[~ballprep.ball_mask(h, 1.0, pad)] = 0.0
        return out
    rho = ballprep.radius_grid(h, pad)
    r_ref = mask_frac * 0.94
    rim = (rho > r_ref) & (rho <= 1.0)
    out = amap.copy()
    if rim.any():
        c = (h - 1) / 2.0
        yy, xx = np.indices((h, w), dtype=np.float32)
        scale = np.where(rim, r_ref / np.maximum(rho, 1e-6), 1.0).astype(np.float32)
        map_x = c + (xx - c) * scale
        map_y = c + (yy - c) * scale
        ext = cv2.remap(amap.astype(np.float32), map_x, map_y,
                        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[rim] = ext[rim]
        out = cv2.GaussianBlur(out, (0, 0), 1.5)
        inner = rho <= r_ref * 0.9
        out[inner] = amap[inner]
    out[rho > 1.0] = 0.0
    return out


def render_overlay(crop: np.ndarray, amap: np.ndarray, threshold: float,
                   hot_xy: tuple[int, int] | None = None,
                   mask_frac: float = ballprep.MASK_FRAC, pad: float = ballprep.PAD,
                   size: int | None = None) -> np.ndarray:
    """Blend the anomaly heatmap over the entire ball disc (radius <= 1.0) with contours and peak."""
    h = crop.shape[0]
    disp_map = full_ball_amap(amap, mask_frac=mask_frac, pad=pad)
    norm = np.clip(disp_map / (2.0 * threshold) * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    vis = crop.copy()
    m = ballprep.ball_mask(h, 1.0, pad)
    vis[m] = (0.55 * vis[m] + 0.45 * heat[m]).astype(np.uint8)
    cont, _ = cv2.findContours((amap >= threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cont, -1, (255, 255, 255), 1)
    if hot_xy:
        cv2.circle(vis, hot_xy, 9, (255, 0, 255), 2)
    if size is not None and size != h:
        vis = cv2.resize(vis, (size, size), interpolation=cv2.INTER_LINEAR)
    return vis


def suspected_type(amap: np.ndarray, crop: np.ndarray, threshold: float) -> str:
    """Rough defect type from the shape of the largest above-threshold blob (always 'suspected')."""
    blob = (amap >= threshold).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(blob)
    if n <= 1:
        return "unknown"
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = lab == k
    area = float(m.sum())
    disc_area = float(ballprep.ball_mask(amap.shape[0]).sum())
    ys, xs = np.nonzero(m)
    if len(xs) >= 5:
        ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
        elong = float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))
    else:
        elong = 1.0
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    disc = ballprep.ball_mask(g.shape[0])
    darker = float(np.median(g[disc]) - np.percentile(g[m], 10))
    if area > 0.20 * disc_area:
        return "rough surface / deformation"
    if elong >= 3.0:
        return "scratch / crack"
    if darker > 25 and area < 0.05 * disc_area:
        return "pit / hole"
    return "dent / flat / other"


class BallInspector:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, threads: int = 4) -> None:
        self.model_dir = Path(model_dir)
        self.manifest = json.loads((self.model_dir / "model_manifest.json").read_text())
        backbone = (self.model_dir / self.manifest["backbone"]).resolve()
        self.features = FeatureExtractor(backbone, threads=threads)
        self.model = RadialPadim.load(self.model_dir / self.manifest["stats_file"])
        self.threshold = float(self.manifest["threshold"])
        self.colour_norm = bool(self.manifest.get("colour_norm", False))
        self.min_frames = int(self.manifest.get("decision", {}).get("min_frames_over_threshold", 2))
        self.severe = float(self.manifest.get("decision", {}).get("severe_factor", 1.5))
        self.r_range: tuple[float, float] | None = None
        self._last_ball: ballprep.Ball | None = None

    # -------------------------------------------------------------- framing hint (live rig)
    def set_expected_radius(self, frac_of_short_side: float | None, tol: float = 0.25) -> None:
        """Tell the detector how big the ball should be (from the framing calibration)."""
        self.r_range = None if not frac_of_short_side else (
            frac_of_short_side * (1 - tol), frac_of_short_side * (1 + tol))

    def reset(self) -> None:
        """Clear per-ball tracking state before scanning a new ball."""
        self._last_ball = None

    # -------------------------------------------------------------- one picture
    def inspect_frame(self, rgb: np.ndarray, meta: dict | None = None, thorough: bool = False) -> FrameResult:
        t0 = time.perf_counter()
        ball = ballprep.find_ball(rgb, r_range=self.r_range, hint=self._last_ball, thorough=thorough)
        if ball is None:
            return FrameResult("NO_BALL", float("inf"), self.threshold, float("inf"),
                               (time.perf_counter() - t0) * 1000, meta=dict(meta or {}))
        self._last_ball = ball
        crop = ballprep.model_input(rgb, ball, self.colour_norm, size=self.model.size, pad=self.model.pad)
        feats = self.features(crop)[0]
        score, amap = self.model.score(feats)
        ratio = score / self.threshold
        yx = np.unravel_index(int(np.argmax(amap)), amap.shape)
        status = "DEFECT" if score >= self.threshold else "OK"
        return FrameResult(
            status=status, score=score, threshold=self.threshold, ratio=ratio,
            latency_ms=(time.perf_counter() - t0) * 1000, ball=ball, crop=crop, amap=amap,
            hot_xy=(int(yx[1]), int(yx[0])),
            suspected=suspected_type(amap, crop, self.threshold) if status == "DEFECT" else "",
            quality=ballprep.ball_quality(crop, self.model.mask_frac), meta=dict(meta or {}),
        )

    # -------------------------------------------------------------- one ball
    def ball_verdict(self, frames: list[FrameResult], expected_frames: int | None = None) -> dict:
        """REWORK if: >= min_frames pictures over threshold, or one picture >= severe x threshold,
        or any picture without a ball, or pictures missing. Otherwise OK."""
        n = len(frames)
        over = [i for i, f in enumerate(frames) if f.status == "DEFECT"]
        no_ball = [i for i, f in enumerate(frames) if f.status == "NO_BALL"]
        scored = [(f.ratio, i) for i, f in enumerate(frames) if f.status != "NO_BALL"]
        worst = max(scored)[1] if scored else (no_ball[0] if no_ball else None)
        worst_ratio = max(scored)[0] if scored else float("inf")
        reason, verdict = "", "OK"
        if n == 0:
            verdict, reason = "REWORK", "NO PICTURES"
        elif expected_frames and n < expected_frames:
            verdict, reason = "REWORK", f"MISSING PICTURES ({n}/{expected_frames})"
        elif no_ball:
            verdict, reason = "REWORK", f"BALL NOT FOUND in {len(no_ball)} picture(s)"
        elif len(over) >= self.min_frames or (over and worst_ratio >= self.severe):
            verdict = "REWORK"
            types = [frames[i].suspected for i in over if frames[i].suspected]
            reason = max(set(types), key=types.count) if types else "anomaly"
            reason = f"suspected {reason}"
        elif len(over) == 1:
            reason = "1 picture slightly over threshold (warning)"
        w = frames[worst] if worst is not None else None
        return {
            "verdict": verdict,
            "reason": reason,
            "pictures": n,
            "pictures_over_threshold": len(over),
            "pictures_without_ball": len(no_ball),
            "worst_index": worst,
            "worst_ratio": None if not np.isfinite(worst_ratio) else round(float(worst_ratio), 3),
            "worst_meta": dict(w.meta) if w else {},
            "threshold": self.threshold,
        }
