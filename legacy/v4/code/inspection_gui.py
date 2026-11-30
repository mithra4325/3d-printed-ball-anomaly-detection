#!/usr/bin/env python3
"""Live inspection workstation GUI for ThangaBalls.

Streams live camera frames to the PaDiM + ResNet18 detector, records spin.mp4
video, tracks capture/processing/total times separately, and cleans up
temporary test images when the dashboard window closes.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import cv2
from PIL import Image, ImageDraw
from libcamera import controls
from picamera2.previews.qt import QPicamera2
from PyQt5 import QtCore, QtGui, QtWidgets

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.session_utils import DEFAULT_ROI_NORM, compute_roi_box  # noqa: E402
from inference.anomaly_detector import (  # noqa: E402
    FramePrediction,
    PadimAnomalyDetector,
    summarize_ball_inspection,
)
from training.common import save_json  # noqa: E402

# Calibrated ball center & radius in the 768x768 crop view (measured on current rig).
BALL_CIRCLE_CX = 0.501
BALL_CIRCLE_CY = 0.734
BALL_CIRCLE_RAD = 0.254


def _discover_models(models_root: Path) -> list[Path]:
    """Return sorted trained model directories containing model_manifest.json."""
    if not models_root.is_dir():
        return []
    preferred = ["padim_resnet18_axis", "padim_resnet18_global"]
    found: dict[str, Path] = {}
    for entry in sorted(models_root.iterdir()):
        if entry.is_dir() and (entry / "model_manifest.json").is_file():
            found[entry.name] = entry
    ordered: list[Path] = []
    for name in preferred:
        if name in found:
            ordered.append(found.pop(name))
    ordered.extend(found.values())
    return ordered


def _build_roi_overlay(size: tuple[int, int], roi_cfg: dict[str, Any] | None) -> np.ndarray:
    """Build a focus reticle aligned to the ball position."""
    w, h = 640, max(1, int(640 * size[1] / max(1, size[0])))
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    box = compute_roi_box(w, h, roi_cfg or DEFAULT_ROI_NORM)
    if box is not None:
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline=(148, 163, 184, 150), width=1)
    cx = int(round(w * BALL_CIRCLE_CX))
    cy = int(round(h * BALL_CIRCLE_CY))
    r = max(12, int(round(min(w, h) * BALL_CIRCLE_RAD)))

    reticle = (34, 197, 94, 210)
    draw.line((cx - 12, cy, cx + 12, cy), fill=reticle, width=2)
    draw.line((cx, cy - 12, cx, cy + 12), fill=reticle, width=2)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=reticle, width=2)
    return np.array(img)


def _pil_to_qpixmap(pil_img: Image.Image) -> QtGui.QPixmap:
    rgb = pil_img.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimg = QtGui.QImage(data, rgb.width, rgb.height, rgb.width * 3, QtGui.QImage.Format_RGB888)
    return QtGui.QPixmap.fromImage(qimg.copy())


def _render_view(
    roi_rgb: np.ndarray,
    anomaly_map: np.ndarray | None,
    threshold: float,
    mode: str = "overlay",
    out_size: int = 360,
    alpha: float = 0.42,
) -> QtGui.QPixmap:
    """Render Original, Heatmap, or Overlay visualization with defect contours."""
    roi_resized = cv2.resize(roi_rgb, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    if mode == "original" or anomaly_map is None:
        return _pil_to_qpixmap(Image.fromarray(roi_resized))

    map_resized = cv2.resize(anomaly_map.astype(np.float32), (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    denom = max(float(threshold) * 2.0, float(np.max(map_resized)), 1e-6)
    norm_u8 = np.clip((map_resized / denom) * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    if mode == "heatmap":
        vis = heat_rgb
    else:
        vis = cv2.addWeighted(roi_resized, 1.0 - alpha, heat_rgb, alpha, 0.0)
        mask = (map_resized >= threshold).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            vis = vis.copy()
            cv2.drawContours(vis, contours, -1, (255, 64, 64), 2)

    return _pil_to_qpixmap(Image.fromarray(vis))


class ScoreGaugeWidget(QtWidgets.QWidget):
    """Horizontal bar gauge showing anomaly score against threshold."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.score = 0.0
        self.threshold = 1.0
        self.severe_factor = 1.5
        self.setMinimumHeight(18)
        self.setMaximumHeight(18)

    def set_values(self, score: float, threshold: float, severe_factor: float = 1.5) -> None:
        self.score = max(0.0, float(score))
        self.threshold = max(1e-6, float(threshold))
        self.severe_factor = max(1.0, float(severe_factor))
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = self.rect().adjusted(1, 2, -1, -2)
        w = max(1, rect.width())
        h = max(1, rect.height())

        max_scale = max(self.threshold * 2.2, self.score * 1.15, 1.0)
        fill_frac = min(1.0, self.score / max_scale)
        thr_frac = min(1.0, self.threshold / max_scale)

        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#e5e7eb"))
        p.drawRoundedRect(rect, 3, 3)

        if self.score >= self.threshold * self.severe_factor:
            bar_color = QtGui.QColor("#dc2626")
        elif self.score >= self.threshold:
            bar_color = QtGui.QColor("#d97706")
        else:
            bar_color = QtGui.QColor("#16a34a")

        fill_w = int(w * fill_frac)
        if fill_w > 0:
            p.setBrush(bar_color)
            p.drawRoundedRect(QtCore.QRect(rect.x(), rect.y(), fill_w, h), 3, 3)

        thr_x = rect.x() + int(w * thr_frac)
        p.setPen(QtGui.QPen(QtGui.QColor("#111827"), 2))
        p.drawLine(thr_x, rect.y() - 1, thr_x, rect.y() + h + 1)
        p.end()


class StreamCameraView(QtWidgets.QLabel):
    """Live camera preview widget backed by v4 StreamCamera.last frames."""

    clarity_updated = QtCore.pyqtSignal(float, float)  # (roi_sharpness, roi_brightness)

    def __init__(self, stream_cam: Any, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.stream_cam = stream_cam
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setStyleSheet("background-color: #f3f4f6; border-radius: 4px;")
        self._last_t_ns: int | None = None
        self._clarity_tick = 0
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()

    def set_overlay(self, _overlay: Any) -> None:
        pass

    def cleanup(self) -> None:
        self._timer.stop()

    def _refresh(self) -> None:
        with self.stream_cam.cond:
            last = self.stream_cam.last
        if last is None or last[0] == self._last_t_ns:
            return
        self._last_t_ns = last[0]
        arr = last[1]
        if arr.ndim != 3 or arr.shape[2] < 3:
            return
        rgb = np.ascontiguousarray(arr[:, :, :3])
        h, w = rgb.shape[:2]

        self._clarity_tick += 1
        if self._clarity_tick % 5 == 0:
            r_px = max(24, int(round(min(w, h) * BALL_CIRCLE_RAD)))
            cx_px = int(round(w * BALL_CIRCLE_CX))
            cy_px = int(round(h * BALL_CIRCLE_CY))
            patch = rgb[max(0, cy_px - r_px):min(h, cy_px + r_px), max(0, cx_px - r_px):min(w, cx_px + r_px)]
            if patch.size >= 64:
                g = patch.astype(np.float32).mean(axis=2)
                lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
                self.clarity_updated.emit(float(lap.var()), float(g.mean()))

        qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg.copy())
        painter = QtGui.QPainter(pix)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        cx = int(round(w * BALL_CIRCLE_CX))
        cy = int(round(h * BALL_CIRCLE_CY))
        r = max(16, int(round(min(w, h) * BALL_CIRCLE_RAD)))
        painter.setPen(QtGui.QPen(QtGui.QColor(22, 163, 74, 220), 2))
        painter.drawEllipse(cx - r, cy - r, 2 * r, 2 * r)
        painter.drawLine(cx - 12, cy, cx + 12, cy)
        painter.drawLine(cx, cy - 12, cx, cy + 12)
        painter.end()
        target = self.size() - QtCore.QSize(4, 4)
        if target.width() > 10 and target.height() > 10:
            pix = pix.scaled(target, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.setPixmap(pix)


class FocusWorker(QtCore.QThread):
    """Runs autofocus or contrast focus sweep asynchronously without blocking the GUI."""

    finished_focus = QtCore.pyqtSignal(str, object)  # (status_message, lens_position_or_none)
    failed_focus = QtCore.pyqtSignal(str)

    def __init__(self, cam: Any, cam_lock: threading.Lock, mode: str = "af") -> None:
        super().__init__()
        self.cam = cam
        self.cam_lock = cam_lock
        self.mode = mode

    def run(self) -> None:
        try:
            if hasattr(self.cam, "last"):
                if self.mode == "sweep" and hasattr(self.cam, "sweep_focus"):
                    pos, sharp = self.cam.sweep_focus()
                    self.finished_focus.emit(
                        f"Focus sweep locked at {pos:.2f} dpt (ball sharpness {sharp:.1f})",
                        pos,
                    )
                else:
                    self.cam.setup()
                    pos = getattr(self.cam, "lens_pos", None)
                    msg = f"Autofocus locked at {pos:.2f} dpt" if pos is not None else "Autofocus & exposure locked"
                    self.finished_focus.emit(msg, pos)
                return

            with self.cam_lock:
                self.cam.set_controls({"AfMode": controls.AfModeEnum.Auto})
                ok = self.cam.autofocus_cycle()
                md = self.cam.capture_metadata()
                pos = md.get("LensPosition")
                if pos is not None:
                    self.cam.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": float(pos)})
            self.finished_focus.emit(
                ("Autofocus locked" if ok else "Autofocus completed (unconfirmed)"),
                pos,
            )
        except Exception as exc:  # noqa: BLE001
            self.failed_focus.emit(str(exc))


class ContinuousInferenceWorker(QtCore.QThread):
    """Continuously evaluates live camera frames with the PaDiM model."""

    frame_checked = QtCore.pyqtSignal(object, str)  # (FramePrediction, timestamp_str)
    worker_error = QtCore.pyqtSignal(str)

    def __init__(
        self,
        cam: Any,
        cam_lock: threading.Lock,
        model_lock: threading.Lock,
        cap_in_progress: threading.Event,
    ) -> None:
        super().__init__()
        self.cam = cam
        self.cam_lock = cam_lock
        self.model_lock = model_lock
        self.cap_in_progress = cap_in_progress
        self.detector: PadimAnomalyDetector | None = None
        self._running = True
        self._paused = False
        self._last_stream_t: int | None = None

    def set_detector(self, detector: PadimAnomalyDetector | None) -> None:
        with self.model_lock:
            self.detector = detector

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        while self._running:
            if self._paused or self.cap_in_progress.is_set():
                self.msleep(35)
                continue

            with self.model_lock:
                detector = self.detector
            if detector is None:
                self.msleep(120)
                continue

            try:
                if hasattr(self.cam, "last"):
                    with self.cam.cond:
                        last = self.cam.last
                    if last is None or last[0] == self._last_stream_t:
                        self.msleep(20)
                        continue
                    self._last_stream_t = last[0]
                    img = Image.fromarray(last[1]).convert("RGB")
                else:
                    with self.cam_lock:
                        if not self._running or self._paused or self.cap_in_progress.is_set():
                            continue
                        img = self.cam.capture_image("main").convert("RGB")

                with self.model_lock:
                    if self.detector is None:
                        continue
                    pred = self.detector.predict_pil(img, axis="X", ball_deg=0.0, frame_index=0)

                ts = datetime.now().strftime("%H:%M:%S.%f")[:-5]
                if self._running and not self._paused:
                    self.frame_checked.emit(pred, ts)
                self.msleep(15)
            except Exception as exc:  # noqa: BLE001
                self.worker_error.emit(str(exc))
                self.msleep(250)


def _save_report_and_cycle_csv(
    out: str,
    out_root: str,
    detector: PadimAnomalyDetector,
    insp_records: list[dict[str, Any]],
    cycle_mode: str,
    step_deg: float,
    cycle_started_at: str,
    capture_duration_s: float,
    processing_duration_s: float,
    min_anomalous_frames: int,
    severe_factor: float,
    aborted: bool,
    ball_id: str | None,
    video_saved: bool,
) -> dict[str, Any]:
    """Build inspection_report.json, inspection_predictions.csv, and cycle_times.csv."""
    total_duration_s = round(capture_duration_s + processing_duration_s, 2)
    cycle_finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    valid = [r for r in insp_records if r["prediction"] != "INFER_ERROR"]
    report = summarize_ball_inspection(
        valid,
        min_anomalous_frames=min_anomalous_frames,
        severe_score_factor=severe_factor,
    )
    report["model_dir"] = str(detector.model_dir)
    report["backend"] = detector.backend_name
    report["inference_errors"] = len(insp_records) - len(valid)
    report["aborted"] = aborted
    report["cycle_mode"] = cycle_mode
    report["step_deg"] = step_deg
    report["cycle_started_at"] = cycle_started_at
    report["cycle_finished_at"] = cycle_finished_at
    report["capture_duration_s"] = capture_duration_s
    report["processing_duration_s"] = processing_duration_s
    report["total_duration_s"] = total_duration_s
    report["spin_duration_s"] = capture_duration_s
    report["cycle_duration_s"] = total_duration_s
    report["video_file"] = "spin.mp4" if video_saved else None
    if ball_id:
        report["ball_id"] = ball_id

    save_json(Path(out) / "inspection_report.json", report)
    with open(os.path.join(out, "inspection_predictions.csv"), "w", newline="") as f:
        fieldnames = [
            "file", "axis", "ball_deg", "frame_index", "elapsed_s", "group",
            "score", "threshold", "is_anomalous", "prediction",
            "latency_ms", "error",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in insp_records:
            writer.writerow({k: rec.get(k) for k in fieldnames})

    cycle_csv = os.path.join(out_root, "cycle_times.csv")
    write_hdr = not os.path.isfile(cycle_csv)
    with open(cycle_csv, "a", newline="") as f:
        c_fields = [
            "started_at", "finished_at", "ball_id", "mode", "step_deg",
            "frames", "normal", "anomalous", "capture_duration_s",
            "processing_duration_s", "total_duration_s", "decision", "out_dir",
        ]
        cw = csv.DictWriter(f, fieldnames=c_fields)
        if write_hdr:
            cw.writeheader()
        cw.writerow({
            "started_at": cycle_started_at,
            "finished_at": cycle_finished_at,
            "ball_id": ball_id or "",
            "mode": cycle_mode,
            "step_deg": step_deg,
            "frames": report["total_images_inspected"],
            "normal": report["normal_predictions"],
            "anomalous": report["anomalous_predictions"],
            "capture_duration_s": capture_duration_s,
            "processing_duration_s": processing_duration_s,
            "total_duration_s": total_duration_s,
            "decision": report["final_ball_decision"],
            "out_dir": out,
        })
    return report


class V4InspectionWorker(QtCore.QThread):
    """Runs firmware v4 fast scan (Q) or stop-and-shoot (G) with video + PaDiM scoring."""

    run_created = QtCore.pyqtSignal(str)
    log_event = QtCore.pyqtSignal(str)
    status_changed = QtCore.pyqtSignal(str)
    timing_updated = QtCore.pyqtSignal(float, float)  # (capture_s, processing_s)
    frame_inspected = QtCore.pyqtSignal(dict, object, dict)  # (record, pred, summary)
    cycle_finished = QtCore.pyqtSignal(dict, str)
    cycle_failed = QtCore.pyqtSignal(str)

    def __init__(
        self,
        cam: Any,
        model_lock: threading.Lock,
        cap_in_progress: threading.Event,
        rotor: Any,
        detector: PadimAnomalyDetector,
        args: Any,
        step_deg: float,
        stop_mode: bool,
        ball_id: str | None,
    ) -> None:
        super().__init__()
        self.cam = cam
        self.model_lock = model_lock
        self.cap_in_progress = cap_in_progress
        self.rotor = rotor
        self.detector = detector
        self.args = args
        self.step_deg = step_deg
        self.stop_mode = stop_mode
        self.ball_id = ball_id
        self._abort_requested = False

    def request_abort(self) -> None:
        self._abort_requested = True
        try:
            self.rotor.send("!")
        except Exception:  # noqa: BLE001
            pass

    def _inspect_and_emit(
        self,
        idx: int,
        axis: str,
        deg: float,
        name: str,
        img: Image.Image,
        elapsed: float,
        insp_records: list[dict[str, Any]],
    ) -> None:
        with self.model_lock:
            pred = self.detector.predict_pil(img, axis=axis, ball_deg=deg, frame_index=idx)
        rec = {
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-5],
            "elapsed_s": round(elapsed, 2),
            "file": name,
            "axis": axis,
            "ball_deg": deg,
            "frame_index": idx,
            "group": pred.group_used,
            "score": pred.score,
            "threshold": pred.threshold,
            "is_anomalous": pred.is_anomalous,
            "prediction": pred.prediction,
            "latency_ms": pred.latency_ms,
            "error": None,
        }
        insp_records.append(rec)
        valid = [r for r in insp_records if r["prediction"] != "INFER_ERROR"]
        summary = summarize_ball_inspection(
            valid,
            min_anomalous_frames=int(getattr(self.args, "min_anomalous_frames", 2)),
            severe_score_factor=float(getattr(self.args, "severe_factor", 1.5)),
        )
        self.frame_inspected.emit(rec, pred, summary)

    def _save_scan_video(self, frames: list[tuple[int, np.ndarray]], out: str) -> bool:
        import poc_spin_live

        if not frames:
            self.log_event.emit("Video skipped: no frames recorded")
            return False
        if not shutil.which("ffmpeg"):
            self.log_event.emit("Video skipped: ffmpeg is not installed")
            return False
        fps = max(1.0, float(getattr(self.cam, "fps", 14.0) or 14.0))
        video_path = os.path.join(out, "spin.mp4")
        poc_spin_live.save_video(frames, video_path, fps)
        ok = os.path.isfile(video_path) and os.path.getsize(video_path) > 0
        self.log_event.emit(f"Video saved: {video_path} ({len(frames)} frames @ {fps:.1f} fps)" if ok else "Video save failed")
        return ok

    def run(self) -> None:
        import poc_spin_live

        out_root = getattr(self.args, "out", "runs")
        out = os.path.join(out_root, datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out, exist_ok=True)
        self.run_created.emit(out)

        cycle_started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        insp_records: list[dict[str, Any]] = []
        capture_duration_s = 0.0
        processing_duration_s = 0.0
        video_saved = False

        try:
            self.status_changed.emit("Preparing camera and rotor...")
            self.log_event.emit(f"Starting v4 scan ({'Stop-and-Shoot' if self.stop_mode else 'Fast Scan'}) -> {out}")
            if not self.cam.running:
                self.cam.setup()

            s_reply = self.rotor.ask(f"S{self.step_deg}")
            self.log_event.emit(f"Rotor spacing S{self.step_deg} -> {s_reply}")

            if self.stop_mode:
                w_reply = self.rotor.ask("W1")
                self.log_event.emit(f"Rotor handshake W1 -> {w_reply}")
                self.cap_in_progress.set()
                self.cam.start_recording()
                cycle_t0 = time.monotonic()
                proc_acc = 0.0
                self.rotor.send("G")
                self.status_changed.emit("Stop-and-shoot capture running...")
                picks, rows, paths = {}, [], {}
                while True:
                    line = self.rotor.readline(120)
                    if line is None:
                        raise TimeoutError("Arduino UNO timed out (no response for 2 minutes)")
                    if line.startswith("CAP"):
                        parts = line.split()
                        idx, axis, deg = int(parts[1]), parts[2], float(parts[3])
                        _, arr = self.cam.frame_after(poc_spin_live.now_ns())
                        name = f"{idx:03d}_{axis}_{deg:05.1f}_DOME.jpg"
                        p = os.path.join(out, name)
                        img = Image.fromarray(arr)
                        img.save(p, quality=95)
                        paths.setdefault(axis, []).append(p)
                        picks[(axis, deg)] = arr
                        rows.append([idx, axis, deg, "DOME", name, "", "0",
                                     f"{poc_spin_live.sharpness(arr):.0f}", f"{arr.mean():.0f}"])

                        t_inf = time.monotonic()
                        self._inspect_and_emit(idx, axis, deg, name, img, time.monotonic() - cycle_t0, insp_records)
                        proc_acc += time.monotonic() - t_inf
                        cap_so_far = max(0.0, (time.monotonic() - cycle_t0) - proc_acc)
                        self.timing_updated.emit(round(cap_so_far, 2), round(proc_acc, 2))
                        self.rotor.send("K")
                        if self._abort_requested:
                            self.rotor.send("!")
                    elif line.startswith(("DONE", "ABORTED")):
                        self.log_event.emit(f"Rotor finished: {line}")
                        break
                frames = self.cam.stop_recording()
                self.cap_in_progress.clear()
                capture_duration_s = round(max(0.0, (time.monotonic() - cycle_t0) - proc_acc), 2)

                proc_t0 = time.monotonic()
                self.status_changed.emit("Saving video and report...")
                poc_spin_live.write_outputs(out, picks, paths, rows)
                if getattr(self.args, "video", True):
                    video_saved = self._save_scan_video(frames, out)
                processing_duration_s = round(proc_acc + (time.monotonic() - proc_t0), 2)
                self.timing_updated.emit(capture_duration_s, processing_duration_s)
            else:
                speed = getattr(self.args, "speed", None)
                if speed:
                    self.log_event.emit(f"Fast step period V{speed} -> {self.rotor.ask(f'V{speed}')}")
                self.cap_in_progress.set()
                cap_t0 = time.monotonic()
                self.cam.start_recording()
                time.sleep(0.15)
                self.rotor.send("Q")
                self.status_changed.emit("Spinning and capturing video...")
                marks: list[tuple[int, str, float, int]] = []
                t0 = time.time()
                while time.time() - t0 < 60:
                    line = self.rotor.readline(5)
                    t = poc_spin_live.now_ns()
                    self.timing_updated.emit(round(time.monotonic() - cap_t0, 2), 0.0)
                    if not line:
                        if self._abort_requested:
                            self.rotor.send("!")
                        continue
                    if line.startswith("M "):
                        _, idx_s, axis, deg_s = line.split()[:4]
                        marks.append((int(idx_s), axis, float(deg_s), t))
                        self.status_changed.emit(f"Capturing: {axis} {float(deg_s):.0f} deg ({len(marks)} marks)")
                    elif line.startswith("DONE"):
                        break
                    elif line.startswith("ABORTED"):
                        self.log_event.emit(f"Rotor aborted: {line}")
                        break
                time.sleep(0.1)
                frames = self.cam.stop_recording()
                self.cap_in_progress.clear()
                capture_duration_s = round(time.monotonic() - cap_t0, 2)
                self.timing_updated.emit(capture_duration_s, 0.0)
                self.log_event.emit(f"Capture finished in {capture_duration_s:.2f} s ({len(marks)} marks, {len(frames)} frames)")

                proc_t0 = time.monotonic()
                if not frames:
                    poc_spin_live._write_marks_only(out, marks)
                    processing_duration_s = round(time.monotonic() - proc_t0, 2)
                else:
                    ft = np.array([f[0] for f in frames], dtype=np.int64)
                    speed_map = {}
                    for ax in ("X", "Y"):
                        m = [x for x in marks if x[1] == ax]
                        if len(m) > 2:
                            speed_map[ax] = (m[-2][2] - m[1][2]) / max(1e-6, (m[-2][3] - m[1][3]) / 1e6)

                    picks, rows, paths = {}, [], {}
                    self.status_changed.emit(f"Processing {len(marks)} frames and saving video...")
                    for idx, axis, deg, t in marks:
                        j = int(np.argmin(np.abs(ft - t)))
                        dt_ms = (ft[j] - t) / 1e6
                        err = abs(dt_ms) * speed_map.get(axis, 0) if 0 < deg < 360 else 0.0
                        arr = frames[j][1]
                        name = f"{idx:03d}_{axis}_{deg:05.1f}_DOME.jpg"
                        p = os.path.join(out, name)
                        img = Image.fromarray(arr)
                        img.save(p, quality=95)
                        paths.setdefault(axis, []).append(p)
                        picks[(axis, deg)] = arr
                        rows.append([idx, axis, deg, "DOME", name, f"{dt_ms:+.1f}", f"{err:.1f}",
                                     f"{poc_spin_live.sharpness(arr):.0f}", f"{arr.mean():.0f}"])
                        self._inspect_and_emit(
                            idx, axis, deg, name, img, max(0.0, (t - marks[0][3]) / 1e9), insp_records
                        )
                        self.timing_updated.emit(capture_duration_s, round(time.monotonic() - proc_t0, 2))

                    poc_spin_live.write_outputs(out, picks, paths, rows)
                    if getattr(self.args, "video", True):
                        video_saved = self._save_scan_video(frames, out)
                    processing_duration_s = round(time.monotonic() - proc_t0, 2)
                    self.timing_updated.emit(capture_duration_s, processing_duration_s)

            report = _save_report_and_cycle_csv(
                out=out,
                out_root=out_root,
                detector=self.detector,
                insp_records=insp_records,
                cycle_mode="Stop-and-Shoot" if self.stop_mode else "Fast Scan",
                step_deg=self.step_deg,
                cycle_started_at=cycle_started_at,
                capture_duration_s=capture_duration_s,
                processing_duration_s=processing_duration_s,
                min_anomalous_frames=int(getattr(self.args, "min_anomalous_frames", 2)),
                severe_factor=float(getattr(self.args, "severe_factor", 1.5)),
                aborted=self._abort_requested,
                ball_id=self.ball_id,
                video_saved=video_saved,
            )
            self.log_event.emit(
                f"Done: Capture {capture_duration_s:.2f} s + Processing {processing_duration_s:.2f} s "
                f"= Total {report['total_duration_s']:.2f} s -> {report['final_ball_decision']}"
            )
            self.cycle_finished.emit(report, out)
        except Exception as exc:  # noqa: BLE001
            self.log_event.emit(f"ERROR: {exc}")
            self.cycle_failed.emit(str(exc))
        finally:
            self.cap_in_progress.clear()


class InspectionWorker(QtCore.QThread):
    """Legacy Picamera2 + Uno stop-and-shoot inspection worker."""

    run_created = QtCore.pyqtSignal(str)
    log_event = QtCore.pyqtSignal(str)
    status_changed = QtCore.pyqtSignal(str)
    timing_updated = QtCore.pyqtSignal(float, float)
    frame_inspected = QtCore.pyqtSignal(dict, object, dict)
    cycle_finished = QtCore.pyqtSignal(dict, str)
    cycle_failed = QtCore.pyqtSignal(str)

    def __init__(
        self,
        cam: Any,
        cam_lock: threading.Lock,
        model_lock: threading.Lock,
        cap_in_progress: threading.Event,
        uno: Any,
        detector: PadimAnomalyDetector,
        out_root: str,
        step_deg: float,
        settle_s: float,
        min_anomalous_frames: int,
        severe_factor: float,
        ball_id: str | None,
    ) -> None:
        super().__init__()
        self.cam = cam
        self.cam_lock = cam_lock
        self.model_lock = model_lock
        self.cap_in_progress = cap_in_progress
        self.uno = uno
        self.detector = detector
        self.out_root = out_root
        self.step_deg = step_deg
        self.settle_s = settle_s
        self.min_anomalous_frames = min_anomalous_frames
        self.severe_factor = severe_factor
        self.ball_id = ball_id
        self._abort_requested = False

    def request_abort(self) -> None:
        self._abort_requested = True
        try:
            self.uno.send("!")
        except Exception:  # noqa: BLE001
            pass

    def _read_uno_line(self, max_wait_s: float = 120.0) -> str | None:
        deadline = time.time() + max_wait_s
        while time.time() < deadline:
            line = self.uno.readline(0.5)
            if line:
                return line
            if self._abort_requested:
                self.uno.send("!")
        return None

    def run(self) -> None:
        import poc_spin_live

        out = os.path.join(self.out_root, datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out, exist_ok=True)
        self.run_created.emit(out)

        rows: list[list[str]] = []
        paths: list[str] = []
        insp_records: list[dict[str, Any]] = []
        encoder_started = False
        cycle_t0 = time.monotonic()
        cycle_started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        proc_acc = 0.0

        try:
            self.status_changed.emit("Focusing and locking camera exposure...")
            self.log_event.emit(f"Starting scan session -> {out}")
            with self.cam_lock:
                poc_spin_live.focus_and_lock(self.cam)
                poc_spin_live.start_video(self.cam, os.path.join(out, "spin.mp4"))
                encoder_started = True

            self.uno.s.reset_input_buffer()
            self.uno.ask(f"S{self.step_deg}")
            self.uno.ask("W1")
            self.uno.send("G")
            self.status_changed.emit("Scanning ball angles...")

            t0 = time.time()
            while True:
                line = self._read_uno_line(120.0)
                if line is None:
                    raise TimeoutError("Arduino UNO timed out (no response for 2 minutes)")
                if line.startswith("CAP"):
                    parts = line.split()
                    _, idx, axis, deg = parts[:4]
                    name = f"{int(idx):03d}_{axis}_{float(deg):05.1f}.jpg"
                    path = os.path.join(out, name)
                    self.cap_in_progress.set()
                    try:
                        time.sleep(self.settle_s)
                        with self.cam_lock:
                            img = self.cam.capture_image("main").convert("RGB")
                        img.save(path, quality=95)
                        paths.append(path)
                        elapsed = time.time() - t0
                        rows.append([idx, axis, deg, name, f"{elapsed:.2f}"])

                        t_inf = time.monotonic()
                        with self.model_lock:
                            pred = self.detector.predict_pil(
                                img, axis=axis, ball_deg=float(deg), frame_index=int(idx)
                            )
                        proc_acc += time.monotonic() - t_inf

                        record = {
                            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-5],
                            "elapsed_s": round(elapsed, 2),
                            "file": name,
                            "axis": axis,
                            "ball_deg": float(deg),
                            "frame_index": int(idx),
                            "group": pred.group_used,
                            "score": pred.score,
                            "threshold": pred.threshold,
                            "is_anomalous": pred.is_anomalous,
                            "prediction": pred.prediction,
                            "latency_ms": pred.latency_ms,
                            "error": None,
                        }
                        insp_records.append(record)
                        valid = [r for r in insp_records if r["prediction"] != "INFER_ERROR"]
                        summary = summarize_ball_inspection(
                            valid,
                            min_anomalous_frames=self.min_anomalous_frames,
                            severe_score_factor=self.severe_factor,
                        )
                        cap_so_far = max(0.0, (time.monotonic() - cycle_t0) - proc_acc)
                        self.timing_updated.emit(round(cap_so_far, 2), round(proc_acc, 2))
                        self.frame_inspected.emit(record, pred, summary)
                    finally:
                        self.cap_in_progress.clear()
                        self.uno.send("K")
                        if self._abort_requested:
                            self.uno.send("!")
                elif line.startswith(("DONE", "ABORTED")):
                    break

            capture_duration_s = round(max(0.0, (time.monotonic() - cycle_t0) - proc_acc), 2)
            proc_t0 = time.monotonic()
            with open(os.path.join(out, "frames.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["index", "axis", "ball_deg", "file", "t_s"])
                w.writerows(rows)
            poc_spin_live.contact_sheet(paths, os.path.join(out, "sheet.jpg"))
            processing_duration_s = round(proc_acc + (time.monotonic() - proc_t0), 2)
            self.timing_updated.emit(capture_duration_s, processing_duration_s)

            report = _save_report_and_cycle_csv(
                out=out,
                out_root=self.out_root,
                detector=self.detector,
                insp_records=insp_records,
                cycle_mode="Stop-and-Shoot",
                step_deg=self.step_deg,
                cycle_started_at=cycle_started_at,
                capture_duration_s=capture_duration_s,
                processing_duration_s=processing_duration_s,
                min_anomalous_frames=self.min_anomalous_frames,
                severe_factor=self.severe_factor,
                aborted=self._abort_requested,
                ball_id=self.ball_id,
                video_saved=os.path.isfile(os.path.join(out, "spin.mp4")),
            )
            self.cycle_finished.emit(report, out)
        except Exception as exc:  # noqa: BLE001
            self.log_event.emit(f"ERROR: {exc}")
            self.cycle_failed.emit(str(exc))
        finally:
            self.cap_in_progress.clear()
            if encoder_started:
                try:
                    with self.cam_lock:
                        self.cam.stop_encoder()
                except Exception:  # noqa: BLE001
                    pass
            try:
                with self.cam_lock:
                    self.cam.set_controls({
                        "AeEnable": True,
                        "AwbEnable": True,
                        "AfMode": controls.AfModeEnum.Continuous,
                    })
            except Exception:  # noqa: BLE001
                pass


class SettingsDialog(QtWidgets.QDialog):
    """Settings dialog for model selection, scan parameters, and serial reconnect."""

    def __init__(self, parent: InspectionWindow) -> None:
        super().__init__(parent)
        self.setWindowTitle("Inspection Settings")
        self.setMinimumWidth(420)
        self.setStyleSheet("""
            QDialog { background-color: #f3f4f6; color: #111827; }
            QLabel { color: #374151; font-size: 12px; }
            QLineEdit, QComboBox, QDoubleSpinBox {
                background-color: #ffffff; border: 1px solid #cbd5e1;
                border-radius: 4px; padding: 5px 8px; color: #111827;
            }
            QPushButton {
                background-color: #ffffff; border: 1px solid #cbd5e1;
                border-radius: 4px; padding: 6px 12px; color: #111827;
            }
            QPushButton:hover { background-color: #e5e7eb; }
        """)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        form.setSpacing(10)

        self.ball_id_edit = QtWidgets.QLineEdit(parent.ball_id)
        self.ball_id_edit.setPlaceholderText("Optional (e.g. ball_001)")
        form.addRow("Ball ID:", self.ball_id_edit)

        self.model_combo = QtWidgets.QComboBox()
        for mdir in parent.model_dirs:
            self.model_combo.addItem(mdir.name, str(mdir))
        if parent.detector is not None:
            idx = self.model_combo.findData(str(parent.detector.model_dir))
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
        form.addRow("Model:", self.model_combo)

        self.cycle_combo = QtWidgets.QComboBox()
        if parent.is_v4:
            self.cycle_combo.addItem("Fast Scan (Q, ~5s)", False)
            self.cycle_combo.addItem("Stop-and-Shoot (G)", True)
            self.cycle_combo.setCurrentIndex(1 if parent.stop_mode else 0)
        else:
            self.cycle_combo.addItem("Stop-and-Shoot (G)", True)
            self.cycle_combo.setCurrentIndex(0)
        form.addRow("Scan Mode:", self.cycle_combo)

        self.step_spin = QtWidgets.QDoubleSpinBox()
        self.step_spin.setRange(5.0, 45.0)
        self.step_spin.setSingleStep(5.0)
        self.step_spin.setDecimals(1)
        self.step_spin.setSuffix(" deg")
        self.step_spin.setValue(parent.step_deg)
        form.addRow("Step Angle:", self.step_spin)

        layout.addLayout(form)

        row = QtWidgets.QHBoxLayout()
        uno_btn = QtWidgets.QPushButton("Reconnect UNO")
        uno_btn.clicked.connect(parent._reconnect_uno)
        row.addWidget(uno_btn)
        row.addStretch()
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        row.addWidget(buttons)
        layout.addLayout(row)


class InspectionWindow(QtWidgets.QMainWindow):
    """Main light-theme inspection workstation for ThangaBalls."""

    MAX_LIVE_LOG_ROWS = 200

    def __init__(
        self,
        cam: Any,
        size: tuple[int, int],
        uno: Any,
        args: Any,
        model_dir: str | None,
    ) -> None:
        super().__init__()
        self.cam = cam
        self.cam_size = size
        self.uno = uno
        self.args = args
        self.ball_id = getattr(args, "ball_id", None) or ""
        self.stop_mode = bool(getattr(args, "stop", False))
        self.step_deg = float(getattr(args, "step", 20.0))
        self.is_v4 = hasattr(self.cam, "last")

        self.cam_lock = threading.Lock()
        self.model_lock = threading.Lock()
        self.cap_in_progress = threading.Event()

        self.detector: PadimAnomalyDetector | None = None
        self.model_dirs = _discover_models(PROJECT_ROOT / "models")
        self.inspection_worker: V4InspectionWorker | InspectionWorker | None = None
        self.live_worker: ContinuousInferenceWorker | None = None
        self.focus_worker: FocusWorker | None = None

        self.reviewing_finished_run = False
        self.last_out_dir: str | None = None
        self.session_run_dirs: list[str] = []
        self._images_cleaned = False
        self._live_fps_t = time.monotonic()
        self.view_mode = "overlay"
        self.current_pred: FramePrediction | None = None
        self.latest_pixmap: QtGui.QPixmap | None = None
        self.row_records: list[dict[str, Any]] = []

        self.setWindowTitle("ThangaBalls — Ball Inspection Station")
        self.resize(1280, 840)
        self._apply_theme()
        self._build_ui()
        self._load_cycle_history()

        if not self.is_v4 and not self.cam.started:
            self.cam.start()
            self.cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})

        self.live_worker = ContinuousInferenceWorker(
            cam=self.cam,
            cam_lock=self.cam_lock,
            model_lock=self.model_lock,
            cap_in_progress=self.cap_in_progress,
        )
        self.live_worker.frame_checked.connect(self._on_live_frame_checked)
        self.live_worker.worker_error.connect(self._on_live_worker_error)

        self._append_event("Application started (test images auto-delete on window close; spin.mp4 is saved)")
        self._load_model(model_dir)
        self._update_roi_overlay()
        self._update_uno_status()
        self.live_worker.start()

        if getattr(args, "auto_start", False):
            QtCore.QTimer.singleShot(500, self.start_inspection)

    def _apply_theme(self) -> None:
        self.setStyleSheet("""
            QMainWindow { background-color: #eef1f5; color: #111827; }
            QWidget { color: #111827; font-family: 'DejaVu Sans', sans-serif; font-size: 12px; }
            QFrame#Panel, QFrame#TopBar {
                background-color: #ffffff;
                border: 1px solid #d1d5db;
                border-radius: 5px;
            }
            QFrame#SubCard {
                background-color: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 5px;
            }
            QLabel#PanelHeader {
                font-size: 12px;
                font-weight: bold;
                color: #1f2937;
            }
            QLabel#Muted {
                color: #4b5563;
                font-size: 11px;
            }
            QLineEdit {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 4px 8px;
                color: #111827;
            }
            QPushButton {
                background-color: #f8fafc;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 6px 12px;
                font-weight: bold;
                color: #1f2937;
            }
            QPushButton:hover { background-color: #e2e8f0; }
            QPushButton:disabled { background-color: #f1f5f9; border-color: #e2e8f0; color: #9ca3af; }
            QPushButton#StartBtn {
                background-color: #15803d;
                border-color: #166534;
                color: #ffffff;
                padding: 7px 16px;
            }
            QPushButton#StartBtn:hover { background-color: #166534; }
            QPushButton#StartBtn:disabled { background-color: #dcfce7; border-color: #bbf7d0; color: #6b7280; }
            QPushButton#StopBtn {
                background-color: #b91c1c;
                border-color: #991b1b;
                color: #ffffff;
            }
            QPushButton#StopBtn:hover { background-color: #991b1b; }
            QPushButton#StopBtn:disabled { background-color: #fee2e2; border-color: #fecaca; color: #9ca3af; }
            QPushButton#ToggleBtn:checked {
                background-color: #1d4ed8;
                border-color: #1e40af;
                color: #ffffff;
            }
            QPushButton#SegBtn {
                background-color: #f3f4f6;
                border: 1px solid #cbd5e1;
                padding: 4px 10px;
                font-size: 11px;
                color: #374151;
            }
            QPushButton#SegBtn:checked {
                background-color: #1d4ed8;
                border-color: #1e40af;
                color: #ffffff;
            }
            QCheckBox { color: #374151; spacing: 6px; }
            QCheckBox::indicator {
                width: 14px; height: 14px; border-radius: 3px;
                border: 1px solid #94a3b8; background: #ffffff;
            }
            QCheckBox::indicator:checked { background: #1d4ed8; border-color: #1e40af; }
            QProgressBar {
                background-color: #f3f4f6;
                border: 1px solid #cbd5e1;
                border-radius: 3px;
                text-align: center;
                height: 15px;
                font-size: 11px;
                color: #111827;
            }
            QProgressBar::chunk { background-color: #2563eb; border-radius: 2px; }
            QTabWidget::pane {
                border: 1px solid #d1d5db;
                background-color: #ffffff;
                border-radius: 4px;
            }
            QTabBar::tab {
                background: #e5e7eb;
                border: 1px solid #d1d5db;
                padding: 5px 16px;
                min-width: 92px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                color: #4b5563;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background: #ffffff;
                color: #111827;
            }
            QTableWidget {
                background-color: #ffffff;
                border: none;
                gridline-color: #e5e7eb;
                selection-background-color: #dbeafe;
                selection-color: #111827;
                color: #111827;
                font-size: 11px;
            }
            QHeaderView::section {
                background-color: #f3f4f6;
                color: #374151;
                padding: 4px 6px;
                border: none;
                border-bottom: 1px solid #d1d5db;
                border-right: 1px solid #e5e7eb;
                font-weight: bold;
                font-size: 11px;
            }
            QPlainTextEdit {
                background-color: #ffffff;
                border: none;
                color: #1f2937;
                font-family: 'DejaVu Sans Mono', monospace;
                font-size: 11px;
            }
        """)

    def _make_metric_box(self, label: str, initial: str = "—") -> tuple[QtWidgets.QFrame, QtWidgets.QLabel]:
        box = QtWidgets.QFrame()
        box.setObjectName("SubCard")
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(2)
        k = QtWidgets.QLabel(label)
        k.setObjectName("Muted")
        v = QtWidgets.QLabel(initial)
        v.setStyleSheet("font-size: 16px; font-weight: bold; color: #111827;")
        lay.addWidget(k)
        lay.addWidget(v)
        return box, v

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # --- Top Status / Verdict Header ---
        top_bar = QtWidgets.QFrame()
        top_bar.setObjectName("TopBar")
        top_lay = QtWidgets.QHBoxLayout(top_bar)
        top_lay.setContentsMargins(12, 8, 12, 8)
        top_lay.setSpacing(14)

        self.verdict_badge = QtWidgets.QLabel("STARTING")
        self.verdict_badge.setAlignment(QtCore.Qt.AlignCenter)
        self.verdict_badge.setMinimumWidth(160)
        self.verdict_badge.setStyleSheet(
            "background-color: #4b5563; color: #ffffff; font-size: 17px; font-weight: bold; "
            "padding: 8px 14px; border-radius: 4px;"
        )
        top_lay.addWidget(self.verdict_badge)

        status_col = QtWidgets.QVBoxLayout()
        status_col.setSpacing(2)
        self.verdict_title = QtWidgets.QLabel("Initializing camera and detector...")
        self.verdict_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #111827;")
        self.verdict_sub = QtWidgets.QLabel("Waiting for first frame")
        self.verdict_sub.setObjectName("Muted")
        status_col.addWidget(self.verdict_title)
        status_col.addWidget(self.verdict_sub)
        top_lay.addLayout(status_col, stretch=1)

        meta_col = QtWidgets.QVBoxLayout()
        meta_col.setSpacing(4)
        meta_row = QtWidgets.QHBoxLayout()
        self.model_status_lbl = QtWidgets.QLabel("Model: —")
        self.model_status_lbl.setObjectName("Muted")
        self.uno_label = QtWidgets.QLabel("UNO: —")
        self.uno_label.setStyleSheet("font-size: 11px; font-weight: bold; color: #4b5563;")
        self.settings_btn = QtWidgets.QPushButton("Settings")
        self.settings_btn.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        self.settings_btn.clicked.connect(self._open_settings)
        meta_row.addWidget(self.model_status_lbl)
        meta_row.addSpacing(10)
        meta_row.addWidget(self.uno_label)
        meta_row.addSpacing(10)
        meta_row.addWidget(self.settings_btn)
        meta_col.addLayout(meta_row)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setMinimumWidth(260)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Live Monitoring")
        meta_col.addWidget(self.progress_bar)
        top_lay.addLayout(meta_col)
        root.addWidget(top_bar)

        # --- Middle Workspace: Camera (Left) + Heatmap Output (Center) + Metrics & Timing (Right) ---
        mid = QtWidgets.QHBoxLayout()
        mid.setSpacing(8)
        root.addLayout(mid, stretch=5)

        cam_panel = QtWidgets.QFrame()
        cam_panel.setObjectName("Panel")
        cam_lay = QtWidgets.QVBoxLayout(cam_panel)
        cam_lay.setContentsMargins(10, 8, 10, 10)
        cam_lay.setSpacing(8)

        cam_hdr = QtWidgets.QHBoxLayout()
        cam_title = QtWidgets.QLabel("Camera Feed")
        cam_title.setObjectName("PanelHeader")
        fps_val = getattr(self.args, "fps", None) or getattr(self.cam, "fps", 14.0)
        self.cam_clarity_lbl = QtWidgets.QLabel("Sharp: — · Bright: —")
        self.cam_clarity_lbl.setObjectName("Muted")
        self.cam_meta = QtWidgets.QLabel(f"{self.cam_size[0]}x{self.cam_size[1]} @ {float(fps_val):.0f} fps")
        self.cam_meta.setObjectName("Muted")
        cam_hdr.addWidget(cam_title)
        cam_hdr.addStretch()
        cam_hdr.addWidget(self.cam_clarity_lbl)
        cam_hdr.addSpacing(10)
        cam_hdr.addWidget(self.cam_meta)
        cam_lay.addLayout(cam_hdr)

        if self.is_v4:
            self.qpicam = StreamCameraView(self.cam)
            self.qpicam.clarity_updated.connect(self._on_clarity_updated)
        else:
            self.qpicam = QPicamera2(self.cam, width=640, height=360, bg_colour=(243, 244, 246), keep_ar=True)
        self.qpicam.setMinimumSize(520, 320)
        cam_lay.addWidget(self.qpicam, stretch=1)

        ctrl_row = QtWidgets.QHBoxLayout()
        ctrl_row.setSpacing(6)
        ctrl_row.addWidget(QtWidgets.QLabel("Ball ID:"))
        self.ball_id_edit = QtWidgets.QLineEdit(self.ball_id)
        self.ball_id_edit.setPlaceholderText("ball_001")
        self.ball_id_edit.setMaximumWidth(130)
        self.ball_id_edit.textChanged.connect(self._on_ball_id_changed)
        ctrl_row.addWidget(self.ball_id_edit)

        ctrl_row.addStretch()
        self.start_btn = QtWidgets.QPushButton("Start Inspection")
        self.start_btn.setObjectName("StartBtn")
        self.start_btn.clicked.connect(self.start_inspection)
        ctrl_row.addWidget(self.start_btn)

        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.abort_inspection)
        ctrl_row.addWidget(self.stop_btn)

        self.live_btn = QtWidgets.QPushButton("Live Check")
        self.live_btn.setObjectName("ToggleBtn")
        self.live_btn.setCheckable(True)
        self.live_btn.setChecked(True)
        self.live_btn.toggled.connect(self._on_live_toggled)
        ctrl_row.addWidget(self.live_btn)

        self.af_btn = QtWidgets.QPushButton("Autofocus")
        self.af_btn.clicked.connect(self._trigger_autofocus)
        ctrl_row.addWidget(self.af_btn)
        cam_lay.addLayout(ctrl_row)

        focus_row = QtWidgets.QHBoxLayout()
        focus_row.setSpacing(6)
        focus_lbl = QtWidgets.QLabel("Focus (dpt):")
        focus_lbl.setObjectName("Muted")
        focus_row.addWidget(focus_lbl)
        self.focus_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.focus_slider.setRange(0, 150)
        init_lens = getattr(self.cam, "lens_pos", None)
        self.focus_slider.setValue(int(round((init_lens if init_lens is not None else 5.0) * 10)))
        self.focus_slider.valueChanged.connect(self._on_focus_slider_changed)
        self.focus_slider.sliderReleased.connect(self._apply_manual_focus)
        focus_row.addWidget(self.focus_slider, stretch=1)
        self.focus_val_lbl = QtWidgets.QLabel(f"{init_lens:.1f} dpt" if init_lens is not None else "— dpt")
        self.focus_val_lbl.setMinimumWidth(54)
        self.focus_val_lbl.setObjectName("Muted")
        focus_row.addWidget(self.focus_val_lbl)
        self.sweep_btn = QtWidgets.QPushButton("Focus Sweep")
        self.sweep_btn.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        self.sweep_btn.clicked.connect(self._trigger_focus_sweep)
        focus_row.addWidget(self.sweep_btn)
        cam_lay.addLayout(focus_row)
        mid.addWidget(cam_panel, stretch=10)

        # Center: Inspection Output (Overlay / Heatmap / Original)
        out_panel = QtWidgets.QFrame()
        out_panel.setObjectName("Panel")
        out_lay = QtWidgets.QVBoxLayout(out_panel)
        out_lay.setContentsMargins(10, 8, 10, 10)
        out_lay.setSpacing(6)

        out_hdr = QtWidgets.QHBoxLayout()
        out_title = QtWidgets.QLabel("Inspection Output")
        out_title.setObjectName("PanelHeader")
        out_hdr.addWidget(out_title)
        out_hdr.addStretch()

        self.view_btn_group = QtWidgets.QButtonGroup(self)
        self.btn_overlay = QtWidgets.QPushButton("Overlay")
        self.btn_heatmap = QtWidgets.QPushButton("Heatmap")
        self.btn_original = QtWidgets.QPushButton("Original")
        for mode_name, btn in (
            ("overlay", self.btn_overlay),
            ("heatmap", self.btn_heatmap),
            ("original", self.btn_original),
        ):
            btn.setObjectName("SegBtn")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, m=mode_name: self._set_view_mode(m))
            self.view_btn_group.addButton(btn)
            out_hdr.addWidget(btn)
        self.btn_overlay.setChecked(True)
        out_lay.addLayout(out_hdr)

        self.overlay_label = QtWidgets.QLabel("Waiting for model output")
        self.overlay_label.setAlignment(QtCore.Qt.AlignCenter)
        self.overlay_label.setMinimumSize(280, 280)
        self.overlay_label.setStyleSheet(
            "background-color: #f3f4f6; border: 1px solid #e5e7eb; border-radius: 4px; color: #6b7280;"
        )
        out_lay.addWidget(self.overlay_label, stretch=1)

        self.out_meta_lbl = QtWidgets.QLabel("Live heatmap")
        self.out_meta_lbl.setObjectName("Muted")
        out_lay.addWidget(self.out_meta_lbl)
        mid.addWidget(out_panel, stretch=9)

        # Right: Live Score Metrics + Cycle Timing Breakdown + Scan Summary
        metrics_panel = QtWidgets.QFrame()
        metrics_panel.setObjectName("Panel")
        m_lay = QtWidgets.QVBoxLayout(metrics_panel)
        m_lay.setContentsMargins(12, 10, 12, 10)
        m_lay.setSpacing(10)

        m_hdr = QtWidgets.QHBoxLayout()
        m_title = QtWidgets.QLabel("Model & Cycle Metrics")
        m_title.setObjectName("PanelHeader")
        self.rate_lbl = QtWidgets.QLabel("—")
        self.rate_lbl.setObjectName("Muted")
        m_hdr.addWidget(m_title)
        m_hdr.addStretch()
        m_hdr.addWidget(self.rate_lbl)
        m_lay.addLayout(m_hdr)

        score_grid = QtWidgets.QHBoxLayout()
        score_grid.setSpacing(8)
        b_score, self.val_score = self._make_metric_box("Current Score")
        b_thresh, self.val_thresh = self._make_metric_box("Threshold")
        b_ratio, self.val_ratio = self._make_metric_box("Score / Thresh")
        score_grid.addWidget(b_score)
        score_grid.addWidget(b_thresh)
        score_grid.addWidget(b_ratio)
        m_lay.addLayout(score_grid)

        self.score_gauge = ScoreGaugeWidget()
        m_lay.addWidget(self.score_gauge)

        # Cycle Timing Breakdown Section
        timing_hdr = QtWidgets.QLabel("Cycle Timing Breakdown")
        timing_hdr.setObjectName("PanelHeader")
        m_lay.addWidget(timing_hdr)

        time_grid = QtWidgets.QHBoxLayout()
        time_grid.setSpacing(8)
        b_cap, self.val_capture_time = self._make_metric_box("Spin / Capture Time", "0.00 s")
        b_proc, self.val_proc_time = self._make_metric_box("Processing Time", "0.00 s")
        b_tot, self.val_total_time = self._make_metric_box("Total Time (Sum)", "0.00 s")
        time_grid.addWidget(b_cap)
        time_grid.addWidget(b_proc)
        time_grid.addWidget(b_tot)
        m_lay.addLayout(time_grid)

        # Scan Totals Section
        scan_hdr = QtWidgets.QLabel("Current Scan Summary")
        scan_hdr.setObjectName("PanelHeader")
        m_lay.addWidget(scan_hdr)

        scan_grid = QtWidgets.QHBoxLayout()
        scan_grid.setSpacing(8)
        b_cnt, self.val_scan_frames = self._make_metric_box("Frames", "0")
        b_ok, self.val_scan_normal = self._make_metric_box("Normal", "0")
        b_bad, self.val_scan_defect = self._make_metric_box("Defective", "0")
        b_pk, self.val_scan_peak = self._make_metric_box("Peak Score", "—")
        scan_grid.addWidget(b_cnt)
        scan_grid.addWidget(b_ok)
        scan_grid.addWidget(b_bad)
        scan_grid.addWidget(b_pk)
        m_lay.addLayout(scan_grid)

        self.video_status_lbl = QtWidgets.QLabel("Video: ready (spin.mp4 saved per cycle; test JPGs auto-deleted on exit)")
        self.video_status_lbl.setObjectName("Muted")
        self.video_status_lbl.setWordWrap(True)
        m_lay.addWidget(self.video_status_lbl)
        m_lay.addStretch()
        mid.addWidget(metrics_panel, stretch=9)

        # --- Bottom Full-Width Log Panel ---
        log_panel = QtWidgets.QFrame()
        log_panel.setObjectName("Panel")
        log_lay = QtWidgets.QVBoxLayout(log_panel)
        log_lay.setContentsMargins(10, 6, 10, 8)
        log_lay.setSpacing(6)

        log_hdr = QtWidgets.QHBoxLayout()
        log_title = QtWidgets.QLabel("Inspection Log")
        log_title.setObjectName("PanelHeader")
        self.log_live_chk = QtWidgets.QCheckBox("Log live frames")
        self.log_live_chk.setChecked(True)
        self.log_summary_lbl = QtWidgets.QLabel("0 entries")
        self.log_summary_lbl.setObjectName("Muted")

        self.resume_live_btn = QtWidgets.QPushButton("Resume Live View")
        self.resume_live_btn.setStyleSheet("padding: 3px 10px; font-size: 11px;")
        self.resume_live_btn.setVisible(False)
        self.resume_live_btn.clicked.connect(self._resume_live_view)

        self.clear_log_btn = QtWidgets.QPushButton("Clear Log")
        self.clear_log_btn.setStyleSheet("padding: 3px 10px; font-size: 11px;")
        self.clear_log_btn.clicked.connect(self._clear_frame_log)

        self.open_out_btn = QtWidgets.QPushButton("Open Output Folder")
        self.open_out_btn.setStyleSheet("padding: 3px 10px; font-size: 11px;")
        self.open_out_btn.setEnabled(False)
        self.open_out_btn.clicked.connect(self._open_output_folder)

        log_hdr.addWidget(log_title)
        log_hdr.addSpacing(12)
        log_hdr.addWidget(self.log_live_chk)
        log_hdr.addSpacing(10)
        log_hdr.addWidget(self.log_summary_lbl)
        log_hdr.addStretch()
        log_hdr.addWidget(self.resume_live_btn)
        log_hdr.addWidget(self.clear_log_btn)
        log_hdr.addWidget(self.open_out_btn)
        log_lay.addLayout(log_hdr)

        self.log_tabs = QtWidgets.QTabWidget()
        self.frame_table = QtWidgets.QTableWidget(0, 10)
        self.frame_table.setHorizontalHeaderLabels(
            ["Time", "Elapsed", "Mode", "Frame", "Axis", "Angle", "Score", "Threshold", "Latency", "Result"]
        )
        hdr = self.frame_table.horizontalHeader()
        hdr.setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        for c_idx in (0, 1, 2, 4, 5):
            hdr.setSectionResizeMode(c_idx, QtWidgets.QHeaderView.ResizeToContents)
        self.frame_table.verticalHeader().setVisible(False)
        self.frame_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.frame_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.frame_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.frame_table.itemSelectionChanged.connect(self._on_table_row_selected)

        self.cycle_table = QtWidgets.QTableWidget(0, 10)
        self.cycle_table.setHorizontalHeaderLabels(
            ["Cycle #", "Started", "Ball ID", "Mode", "Frames", "Spin / Capture", "Processing", "Total Time", "Verdict", "Output"]
        )
        chdr = self.cycle_table.horizontalHeader()
        chdr.setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        for c_idx in (0, 3, 4, 5, 6, 7, 8):
            chdr.setSectionResizeMode(c_idx, QtWidgets.QHeaderView.ResizeToContents)
        self.cycle_table.verticalHeader().setVisible(False)
        self.cycle_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.cycle_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)

        self.event_log = QtWidgets.QPlainTextEdit()
        self.event_log.setReadOnly(True)
        self.event_log.setMaximumBlockCount(500)

        self.log_tabs.addTab(self.frame_table, "Frame Log")
        self.log_tabs.addTab(self.cycle_table, "Cycle History")
        self.log_tabs.addTab(self.event_log, "System Log")
        log_lay.addWidget(self.log_tabs)
        root.addWidget(log_panel, stretch=3)

    def _append_event(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.event_log.appendPlainText(f"[{ts}] {message}")

    def _on_ball_id_changed(self, text: str) -> None:
        self.ball_id = text.strip()

    def _load_model(self, model_dir: str | None) -> None:
        target = model_dir
        if not target and self.model_dirs:
            target = str(self.model_dirs[0])
        if not target:
            self.detector = None
            if self.live_worker:
                self.live_worker.set_detector(None)
            self.model_status_lbl.setText("Model: none")
            self._set_banner("NO MODEL", "#9f2222", "No trained model found under models/", "Train a model first.")
            self.start_btn.setEnabled(False)
            return

        try:
            apply_roi = (not self.is_v4) or (float(getattr(self.args, "crop", 0.30)) >= 0.7)
            det = PadimAnomalyDetector(
                model_dir=target,
                backend=self.args.backend,
                apply_roi_on_input=apply_roi,
            )
            self.detector = det
            if self.live_worker:
                self.live_worker.set_detector(det)
            self.model_status_lbl.setText(f"Model: {Path(target).name}")
            self._append_event(f"Loaded model {Path(target).name} ({det.backend_name}, mode={det.view_mode})")
            self._update_roi_overlay()
            self._update_uno_status()
        except Exception as exc:  # noqa: BLE001
            self.detector = None
            if self.live_worker:
                self.live_worker.set_detector(None)
            self._append_event(f"Model load failed: {exc}")
            self._set_banner("ERROR", "#9f2222", "Failed to load model", str(exc))
            self.start_btn.setEnabled(False)

    def _update_roi_overlay(self) -> None:
        roi_cfg = self.detector.roi_cfg if self.detector else DEFAULT_ROI_NORM
        overlay = _build_roi_overlay(self.cam_size, roi_cfg)
        try:
            self.qpicam.set_overlay(overlay)
        except Exception:  # noqa: BLE001
            pass

    def _update_uno_status(self) -> None:
        if self.uno is not None:
            port_txt = getattr(self.uno, "port", "connected")
            self.uno_label.setText(f"UNO: {port_txt}")
            self.uno_label.setStyleSheet("font-size: 11px; font-weight: bold; color: #15803d;")
            self.start_btn.setEnabled(
                self.detector is not None and not (self.inspection_worker and self.inspection_worker.isRunning())
            )
        else:
            self.uno_label.setText("UNO: Not connected")
            self.uno_label.setStyleSheet("font-size: 11px; font-weight: bold; color: #b91c1c;")
            self.start_btn.setEnabled(False)

    def _reconnect_uno(self) -> None:
        import poc_spin_live

        try:
            port = self.args.port or poc_spin_live.find_port()
            self.uno = poc_spin_live.Rotor(port) if self.is_v4 else poc_spin_live.Uno(port)
            self._append_event(f"Connected to Arduino UNO on {port}")
            self._update_uno_status()
            QtWidgets.QMessageBox.information(self, "UNO Connected", f"Connected to rotor on {port}")
        except BaseException as exc:
            self._append_event(f"UNO connection failed: {exc}")
            QtWidgets.QMessageBox.warning(self, "UNO Connection Failed", str(exc))

    def _open_settings(self) -> None:
        if self.inspection_worker and self.inspection_worker.isRunning():
            return
        dlg = SettingsDialog(self)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            self.ball_id = dlg.ball_id_edit.text().strip()
            self.ball_id_edit.setText(self.ball_id)
            if self.is_v4:
                self.stop_mode = bool(dlg.cycle_combo.currentData())
            self.step_deg = float(dlg.step_spin.value())
            chosen_model = dlg.model_combo.currentData()
            if chosen_model and (self.detector is None or str(self.detector.model_dir) != chosen_model):
                self._load_model(chosen_model)

    def _on_clarity_updated(self, sharp: float, bright: float) -> None:
        if sharp >= 20.0:
            color = "#15803d"
        elif sharp >= 12.0:
            color = "#b45309"
        else:
            color = "#b91c1c"
        self.cam_clarity_lbl.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: bold;")
        self.cam_clarity_lbl.setText(f"Sharp: {sharp:.1f} · Bright: {bright:.0f}")

    def _on_focus_slider_changed(self, value: int) -> None:
        dpt = value / 10.0
        self.focus_val_lbl.setText(f"{dpt:.1f} dpt")

    def _apply_manual_focus(self) -> None:
        if (self.inspection_worker and self.inspection_worker.isRunning()) or (
            self.focus_worker and self.focus_worker.isRunning()
        ):
            return
        dpt = self.focus_slider.value() / 10.0
        try:
            if hasattr(self.cam, "set_lens_position"):
                self.cam.set_lens_position(dpt)
            elif not self.is_v4:
                with self.cam_lock:
                    self.cam.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": float(dpt)})
            self._append_event(f"Manual focus set to {dpt:.1f} dpt")
        except Exception as exc:  # noqa: BLE001
            self._append_event(f"Manual focus error: {exc}")

    def _start_focus_task(self, mode: str) -> None:
        if (self.inspection_worker and self.inspection_worker.isRunning()) or (
            self.focus_worker and self.focus_worker.isRunning()
        ):
            return
        self.af_btn.setEnabled(False)
        self.sweep_btn.setEnabled(False)
        self.focus_slider.setEnabled(False)
        self._append_event("Running peak focus sweep..." if mode == "sweep" else "Running autofocus & exposure lock...")
        self.focus_worker = FocusWorker(self.cam, self.cam_lock, mode=mode)
        self.focus_worker.finished_focus.connect(self._on_focus_finished)
        self.focus_worker.failed_focus.connect(self._on_focus_failed)
        self.focus_worker.start()

    def _on_focus_finished(self, msg: str, lens_pos: object) -> None:
        self.af_btn.setEnabled(True)
        self.sweep_btn.setEnabled(True)
        self.focus_slider.setEnabled(True)
        if isinstance(lens_pos, (int, float)):
            self.focus_slider.blockSignals(True)
            self.focus_slider.setValue(int(round(float(lens_pos) * 10)))
            self.focus_slider.blockSignals(False)
            self.focus_val_lbl.setText(f"{float(lens_pos):.1f} dpt")
        self._append_event(msg)

    def _on_focus_failed(self, err: str) -> None:
        self.af_btn.setEnabled(True)
        self.sweep_btn.setEnabled(True)
        self.focus_slider.setEnabled(True)
        self._append_event(f"Focus error: {err}")

    def _trigger_autofocus(self) -> None:
        self._start_focus_task("af")

    def _trigger_focus_sweep(self) -> None:
        self._start_focus_task("sweep")

    def _on_live_toggled(self, checked: bool) -> None:
        if self.live_worker:
            self.live_worker.set_paused(not checked)
        if checked and self.reviewing_finished_run:
            self._resume_live_view()
        elif not checked and not (self.inspection_worker and self.inspection_worker.isRunning()):
            self.rate_lbl.setText("Live paused")
            self._append_event("Live checking paused")
        elif checked:
            self._append_event("Live checking resumed")

    def _resume_live_view(self) -> None:
        self.reviewing_finished_run = False
        self.resume_live_btn.setVisible(False)
        if not self.live_btn.isChecked():
            self.live_btn.setChecked(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Live Monitoring")
        self._append_event("Returned to live monitoring mode")

    def _set_view_mode(self, mode: str) -> None:
        self.view_mode = mode
        self._update_view_pixmap()

    def _update_view_pixmap(self) -> None:
        if self.current_pred is None or self.current_pred.roi_rgb is None:
            return
        self.latest_pixmap = _render_view(
            roi_rgb=self.current_pred.roi_rgb,
            anomaly_map=self.current_pred.anomaly_map,
            threshold=self.current_pred.threshold,
            mode=self.view_mode,
            out_size=360,
        )
        if not self.latest_pixmap.isNull():
            scaled = self.latest_pixmap.scaled(
                self.overlay_label.size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            self.overlay_label.setPixmap(scaled)

    def _on_table_row_selected(self) -> None:
        sel = self.frame_table.selectionModel()
        if sel is None:
            return
        rows = sel.selectedRows()
        if not rows:
            return
        row_idx = rows[0].row()
        if 0 <= row_idx < len(self.row_records):
            entry = self.row_records[row_idx]
            pred = entry.get("pred")
            if pred is not None:
                self.current_pred = pred
                self._update_view_pixmap()
                self._update_score_display(pred.score, pred.threshold)
                self.out_meta_lbl.setText(
                    f"Row {row_idx + 1} · score {pred.score:.2f} / thr {pred.threshold:.2f} · {pred.prediction}"
                )

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self.latest_pixmap is not None and not self.latest_pixmap.isNull():
            scaled = self.latest_pixmap.scaled(
                self.overlay_label.size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            self.overlay_label.setPixmap(scaled)

    def _clear_frame_log(self) -> None:
        self.frame_table.setRowCount(0)
        self.row_records.clear()
        self.log_summary_lbl.setText("0 entries")

    def _append_frame_log_row(
        self,
        ts: str,
        elapsed_txt: str,
        mode: str,
        frame_name: str,
        axis: str,
        angle_txt: str,
        score: float,
        threshold: float,
        latency_ms: float,
        result: str,
        is_anomalous: bool,
        max_rows: int | None = None,
        pred: FramePrediction | None = None,
    ) -> None:
        if max_rows is not None:
            while self.frame_table.rowCount() >= max_rows:
                self.frame_table.removeRow(0)
                if self.row_records:
                    self.row_records.pop(0)

        row_idx = self.frame_table.rowCount()
        self.frame_table.insertRow(row_idx)
        self.row_records.append(
            {
                "pred": pred,
                "score": score,
                "threshold": threshold,
            }
        )
        vals = [
            ts,
            elapsed_txt,
            mode,
            frame_name,
            axis,
            angle_txt,
            f"{score:.2f}",
            f"{threshold:.2f}",
            f"{latency_ms:.0f} ms",
            result,
        ]
        for col_idx, val in enumerate(vals):
            item = QtWidgets.QTableWidgetItem(val)
            item.setTextAlignment(QtCore.Qt.AlignCenter if col_idx != 3 else (QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter))
            if col_idx == 9:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                if result == "INFER_ERROR":
                    item.setForeground(QtGui.QColor("#c2410c"))
                elif is_anomalous:
                    item.setForeground(QtGui.QColor("#b91c1c"))
                else:
                    item.setForeground(QtGui.QColor("#15803d"))
            self.frame_table.setItem(row_idx, col_idx, item)
        self.frame_table.scrollToBottom()
        self.log_summary_lbl.setText(f"{self.frame_table.rowCount()} entries")

    def _append_cycle_history_row(
        self,
        started_at: str,
        ball_id: str,
        mode: str,
        frames: int,
        capture_s: float,
        proc_s: float,
        total_s: float,
        decision: str,
        out_dir: str,
    ) -> None:
        row_idx = self.cycle_table.rowCount()
        self.cycle_table.insertRow(row_idx)
        vals = [
            str(row_idx + 1),
            started_at,
            ball_id or "—",
            mode,
            str(frames),
            f"{capture_s:.2f} s",
            f"{proc_s:.2f} s",
            f"{total_s:.2f} s",
            decision,
            out_dir,
        ]
        for col_idx, val in enumerate(vals):
            item = QtWidgets.QTableWidgetItem(val)
            item.setTextAlignment(QtCore.Qt.AlignCenter if col_idx not in (1, 9) else (QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter))
            if col_idx == 8:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                if decision == "DEFECTIVE":
                    item.setForeground(QtGui.QColor("#b91c1c"))
                elif decision == "NORMAL":
                    item.setForeground(QtGui.QColor("#15803d"))
                else:
                    item.setForeground(QtGui.QColor("#b45309"))
            self.cycle_table.setItem(row_idx, col_idx, item)
        self.cycle_table.scrollToBottom()

    def _load_cycle_history(self) -> None:
        cycle_csv = os.path.join(getattr(self.args, "out", "runs"), "cycle_times.csv")
        if not os.path.isfile(cycle_csv):
            return
        try:
            with open(cycle_csv, "r", newline="") as f:
                for row in csv.DictReader(f):
                    cap_s = float(row.get("capture_duration_s", row.get("spin_duration_s", 0.0)) or 0.0)
                    proc_s = float(row.get("processing_duration_s", 0.0) or 0.0)
                    tot_s = float(row.get("total_duration_s", row.get("cycle_duration_s", cap_s + proc_s)) or 0.0)
                    self._append_cycle_history_row(
                        started_at=row.get("started_at", ""),
                        ball_id=row.get("ball_id", ""),
                        mode=row.get("mode", ""),
                        frames=int(float(row.get("frames", 0) or 0)),
                        capture_s=cap_s,
                        proc_s=proc_s,
                        total_s=tot_s,
                        decision=row.get("decision", ""),
                        out_dir=row.get("out_dir", ""),
                    )
        except Exception as exc:  # noqa: BLE001
            self._append_event(f"Could not load cycle_times.csv: {exc}")

    def _on_timing_updated(self, capture_s: float, proc_s: float) -> None:
        total_s = capture_s + proc_s
        self.val_capture_time.setText(f"{capture_s:.2f} s")
        self.val_proc_time.setText(f"{proc_s:.2f} s")
        self.val_total_time.setText(f"{total_s:.2f} s")

    def _on_run_created(self, out_dir: str) -> None:
        if out_dir not in self.session_run_dirs:
            self.session_run_dirs.append(out_dir)

    def _set_banner(self, badge: str, bg_hex: str, title: str, subtitle: str) -> None:
        self.verdict_badge.setText(badge)
        self.verdict_badge.setStyleSheet(
            f"background-color: {bg_hex}; color: #ffffff; font-size: 17px; font-weight: bold; "
            "padding: 8px 14px; border-radius: 4px;"
        )
        self.verdict_title.setText(title)
        self.verdict_sub.setText(subtitle)

    def _update_score_display(self, score: float, thr: float) -> None:
        ratio = score / max(thr, 1e-6)
        self.val_score.setText(f"{score:.2f}")
        self.val_thresh.setText(f"{thr:.2f}")
        self.val_ratio.setText(f"{ratio:.2f}x")
        self.score_gauge.set_values(score, thr, float(self.args.severe_factor))

    def _on_live_frame_checked(self, pred: FramePrediction, ts: str) -> None:
        if self.reviewing_finished_run or self.cap_in_progress.is_set():
            return

        now = time.monotonic()
        dt = max(1e-3, now - self._live_fps_t)
        self._live_fps_t = now
        fps = min(30.0, 1.0 / dt)
        self.rate_lbl.setText(f"{fps:.1f} fps · {pred.latency_ms:.0f} ms")
        self.current_pred = pred
        self._update_view_pixmap()
        self.out_meta_lbl.setText(
            f"Live · group={pred.group_used} · {pred.score:.2f} / {pred.threshold:.2f} · {pred.prediction}"
        )
        self._update_score_display(pred.score, pred.threshold)

        is_scanning = bool(self.inspection_worker and self.inspection_worker.isRunning())
        if not is_scanning:
            ratio = pred.score / max(pred.threshold, 1e-6)
            if pred.is_anomalous:
                self._set_banner(
                    "DEFECTIVE",
                    "#b91c1c",
                    "Live view: Defect detected",
                    f"Score {pred.score:.2f} >= threshold {pred.threshold:.2f} ({ratio:.2f}x)",
                )
            else:
                self._set_banner(
                    "NORMAL",
                    "#22723b",
                    "Live view: Surface normal",
                    f"Score {pred.score:.2f} < threshold {pred.threshold:.2f} ({ratio:.2f}x)",
                )

            if self.log_live_chk.isChecked():
                self._append_frame_log_row(
                    ts=ts,
                    elapsed_txt="—",
                    mode="LIVE",
                    frame_name="live_stream",
                    axis=pred.group_used,
                    angle_txt="live",
                    score=pred.score,
                    threshold=pred.threshold,
                    latency_ms=pred.latency_ms,
                    result=pred.prediction,
                    is_anomalous=pred.is_anomalous,
                    max_rows=self.MAX_LIVE_LOG_ROWS,
                    pred=pred,
                )

    def _on_live_worker_error(self, err: str) -> None:
        self.rate_lbl.setText("Live error")
        self._append_event(f"Live worker warning: {err}")

    def _expected_stop_count(self, step_deg: float) -> int:
        stops_per_axis = int(round(360.0 / step_deg)) + 1
        return 2 * stops_per_axis

    def start_inspection(self) -> None:
        if self.inspection_worker and self.inspection_worker.isRunning():
            return
        if self.uno is None or self.detector is None:
            return

        self.reviewing_finished_run = False
        self.resume_live_btn.setVisible(False)
        self.last_out_dir = None
        self.open_out_btn.setEnabled(False)
        self._clear_frame_log()

        self.val_capture_time.setText("0.00 s")
        self.val_proc_time.setText("0.00 s")
        self.val_total_time.setText("0.00 s")
        self.val_scan_frames.setText("0")
        self.val_scan_normal.setText("0")
        self.val_scan_defect.setText("0")
        self.val_scan_peak.setText("—")
        self.video_status_lbl.setText("Video: recording spin.mp4...")

        total_est = self._expected_stop_count(self.step_deg)
        self.progress_bar.setRange(0, max(1, total_est))
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(f"0 / {total_est}")

        self._set_banner(
            "STARTING",
            "#1d4ed8",
            "Starting spin and capture...",
            "Preparing camera and rotor.",
        )

        self.start_btn.setEnabled(False)
        self.af_btn.setEnabled(False)
        self.sweep_btn.setEnabled(False)
        self.focus_slider.setEnabled(False)
        self.settings_btn.setEnabled(False)
        self.ball_id_edit.setEnabled(False)
        self.stop_btn.setEnabled(True)

        if self.is_v4:
            self.inspection_worker = V4InspectionWorker(
                cam=self.cam,
                model_lock=self.model_lock,
                cap_in_progress=self.cap_in_progress,
                rotor=self.uno,
                detector=self.detector,
                args=self.args,
                step_deg=self.step_deg,
                stop_mode=self.stop_mode,
                ball_id=self.ball_id or None,
            )
        else:
            self.inspection_worker = InspectionWorker(
                cam=self.cam,
                cam_lock=self.cam_lock,
                model_lock=self.model_lock,
                cap_in_progress=self.cap_in_progress,
                uno=self.uno,
                detector=self.detector,
                out_root=getattr(self.args, "out", "runs"),
                step_deg=self.step_deg,
                settle_s=float(getattr(self.args, "settle", 0.1)),
                min_anomalous_frames=int(self.args.min_anomalous_frames),
                severe_factor=float(self.args.severe_factor),
                ball_id=self.ball_id or None,
            )
        self.inspection_worker.run_created.connect(self._on_run_created)
        self.inspection_worker.log_event.connect(self._append_event)
        self.inspection_worker.status_changed.connect(self._on_status_changed)
        self.inspection_worker.timing_updated.connect(self._on_timing_updated)
        self.inspection_worker.frame_inspected.connect(self._on_frame_inspected)
        self.inspection_worker.cycle_finished.connect(self._on_cycle_finished)
        self.inspection_worker.cycle_failed.connect(self._on_cycle_failed)
        self.inspection_worker.start()

    def abort_inspection(self) -> None:
        if self.inspection_worker and self.inspection_worker.isRunning():
            self.stop_btn.setEnabled(False)
            self._append_event("Abort requested by operator")
            self.verdict_title.setText("Stopping rotor...")
            self.inspection_worker.request_abort()

    def _on_status_changed(self, msg: str) -> None:
        self.verdict_title.setText(msg)

    def _on_frame_inspected(self, rec: dict[str, Any], pred: FramePrediction | None, summary: dict[str, Any]) -> None:
        total = summary.get("total_images_inspected", 0)
        norm = summary.get("normal_predictions", 0)
        anom = summary.get("anomalous_predictions", 0)
        peak = summary.get("highest_anomaly_score", 0.0)
        if total > self.progress_bar.maximum():
            self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(total)
        self.progress_bar.setFormat(f"{total} / {self.progress_bar.maximum()}")

        if pred is not None:
            self.current_pred = pred
            self._update_view_pixmap()
            self.out_meta_lbl.setText(
                f"{rec['axis']} {rec['ball_deg']:.0f}° · score {pred.score:.2f} / thr {pred.threshold:.2f} · {pred.prediction}"
            )
        self._update_score_display(float(rec["score"]), float(rec["threshold"]))
        self.val_scan_frames.setText(str(total))
        self.val_scan_normal.setText(str(norm))
        self.val_scan_defect.setText(str(anom))
        self.val_scan_peak.setText(f"{peak:.2f}")

        decision = summary.get("final_ball_decision", "NORMAL")
        if decision == "DEFECTIVE":
            self._set_banner(
                "DEFECTIVE",
                "#b91c1c",
                f"Scan: Defect detected ({anom} anomalous out of {total})",
                summary.get("decision_reason", ""),
            )
        elif decision == "NORMAL_WITH_WARNING":
            self._set_banner(
                "WARNING",
                "#b45309",
                f"Scan: 1 borderline frame at {rec['axis']} {rec['ball_deg']:.0f} deg",
                summary.get("decision_reason", ""),
            )
        else:
            self._set_banner(
                "CHECKING",
                "#1d4ed8",
                f"Scan: {rec['axis']} {rec['ball_deg']:.0f} deg — normal so far ({total} checked)",
                f"Latest score {rec['score']:.2f} < threshold {rec['threshold']:.2f}",
            )

        self._append_frame_log_row(
            ts=rec.get("timestamp", ""),
            elapsed_txt=f"{rec.get('elapsed_s', 0.0):.1f} s",
            mode="SCAN",
            frame_name=rec["file"],
            axis=str(rec["axis"]),
            angle_txt=f"{rec['ball_deg']:.1f} deg",
            score=float(rec["score"]),
            threshold=float(rec["threshold"]),
            latency_ms=float(rec["latency_ms"]),
            result=str(rec["prediction"]),
            is_anomalous=bool(rec["is_anomalous"]),
            max_rows=None,
            pred=pred,
        )

    def _on_cycle_finished(self, report: dict[str, Any], out_dir: str) -> None:
        self._restore_controls()
        self.last_out_dir = out_dir
        self.open_out_btn.setEnabled(True)
        self.reviewing_finished_run = True
        self.resume_live_btn.setVisible(True)

        if self.frame_table.rowCount() > 0:
            best_row = 0
            best_score = -1.0
            for r in range(self.frame_table.rowCount()):
                item = self.frame_table.item(r, 6)
                try:
                    val = float(item.text()) if item is not None else -1.0
                except ValueError:
                    val = -1.0
                if val > best_score:
                    best_score = val
                    best_row = r
            self.frame_table.selectRow(best_row)
            self.frame_table.scrollToItem(self.frame_table.item(best_row, 0))

        total = report.get("total_images_inspected", 0)
        anom = report.get("anomalous_predictions", 0)
        peak = report.get("highest_anomaly_score", 0.0)
        decision = report.get("final_ball_decision", "INCOMPLETE")
        cap_s = float(report.get("capture_duration_s", 0.0))
        proc_s = float(report.get("processing_duration_s", 0.0))
        tot_s = float(report.get("total_duration_s", cap_s + proc_s))

        self.val_capture_time.setText(f"{cap_s:.2f} s")
        self.val_proc_time.setText(f"{proc_s:.2f} s")
        self.val_total_time.setText(f"{tot_s:.2f} s")
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(total)
        self.progress_bar.setFormat(f"Done ({total}/{total} · {tot_s:.1f}s)")

        vid_name = report.get("video_file")
        if vid_name and os.path.isfile(os.path.join(out_dir, vid_name)):
            self.video_status_lbl.setText(f"Video saved: {os.path.join(out_dir, vid_name)} (test JPGs deleted on exit)")
        else:
            self.video_status_lbl.setText("Video: not saved (check ffmpeg)")

        self._append_cycle_history_row(
            started_at=report.get("cycle_started_at", ""),
            ball_id=report.get("ball_id", ""),
            mode=report.get("cycle_mode", ""),
            frames=total,
            capture_s=cap_s,
            proc_s=proc_s,
            total_s=tot_s,
            decision=decision,
            out_dir=out_dir,
        )

        timing_str = f"Capture {cap_s:.2f}s + Processing {proc_s:.2f}s = Total {tot_s:.2f}s"
        if report.get("aborted"):
            self._set_banner(
                f"ABORTED ({decision})",
                "#9a3412",
                f"Scan aborted at {total} frames ({anom} anomalous, peak {peak:.2f})",
                timing_str,
            )
        elif decision == "DEFECTIVE":
            self._set_banner(
                "DEFECTIVE",
                "#b91c1c",
                f"Final Verdict: DEFECTIVE ({anom}/{total} anomalous, peak {peak:.2f})",
                timing_str,
            )
        elif decision == "NORMAL_WITH_WARNING":
            self._set_banner(
                "WARNING",
                "#b45309",
                f"Final Verdict: NORMAL WITH WARNING (1 borderline frame, peak {peak:.2f})",
                timing_str,
            )
        else:
            self._set_banner(
                "NORMAL",
                "#22723b",
                f"Final Verdict: NORMAL ({total}/{total} frames passed, peak {peak:.2f})",
                timing_str,
            )

    def _on_cycle_failed(self, err: str) -> None:
        self._restore_controls()
        self._set_banner("ERROR", "#9f2222", "Scan failed", err)
        QtWidgets.QMessageBox.critical(self, "Inspection Error", err)

    def _restore_controls(self) -> None:
        self.stop_btn.setEnabled(False)
        self.af_btn.setEnabled(True)
        self.sweep_btn.setEnabled(True)
        self.focus_slider.setEnabled(True)
        self.settings_btn.setEnabled(True)
        self.ball_id_edit.setEnabled(True)
        self._update_uno_status()

    def _open_output_folder(self) -> None:
        if self.last_out_dir and os.path.isdir(self.last_out_dir):
            subprocess.Popen(["xdg-open", self.last_out_dir])

    def _cleanup_session_images(self) -> None:
        """Delete per-run test images when closing the dashboard while keeping spin.mp4 & reports."""
        if self._images_cleaned:
            return
        self._images_cleaned = True
        deleted = 0
        for run_dir in self.session_run_dirs:
            p = Path(run_dir)
            if not p.is_dir():
                continue
            for img_file in p.rglob("*"):
                if img_file.is_file() and img_file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    try:
                        img_file.unlink()
                        deleted += 1
                    except OSError:
                        pass
            vis_dir = p / "visualizations"
            if vis_dir.is_dir():
                shutil.rmtree(vis_dir, ignore_errors=True)
        if deleted:
            print(f"Cleaned up {deleted} temporary test image(s) from {len(self.session_run_dirs)} run(s)")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self.focus_worker and self.focus_worker.isRunning():
            self.focus_worker.wait(2000)
        if self.live_worker:
            self.live_worker.stop()
            self.live_worker.wait(1500)
        if self.inspection_worker and self.inspection_worker.isRunning():
            self.inspection_worker.request_abort()
            self.inspection_worker.wait(3000)
        try:
            self.qpicam.cleanup()
        except Exception:  # noqa: BLE001
            pass
        self._cleanup_session_images()
        event.accept()


def launch_inspection_gui(cam: Any, size: tuple[int, int], uno: Any, args: Any, model_dir: str | None) -> int:
    """Run the PyQt5 live inspection workstation (QApplication must already exist)."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        raise RuntimeError("QApplication must be created before launch_inspection_gui")
    win = InspectionWindow(cam=cam, size=size, uno=uno, args=args, model_dir=model_dir)
    win.show()
    return app.exec_()
