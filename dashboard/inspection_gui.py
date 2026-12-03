#!/usr/bin/env python3
"""ThangaBalls live inspection dashboard (PyQt5).

Live Inspection tab:
    live camera view, OK / REWORK verdict with worst-frame heatmap, batch counters,
    Inspect / Stop / Export controls, and recent ball history.
Frames & Setup tab:
    per-frame scores & heatmap viewer for the last ball, scan mode, camera re-lock,
    flicker test, and run folder shortcut.

Every ball is appended to reports/batches/<batch>.csv. Pictures of REWORK balls are
kept in runs/<time>/; pictures of OK balls are deleted after inspection (the contact
sheet, worst-picture overlay and CSV records are always kept).

Launched by poc_spin_live.py.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

import sys
ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "model"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from capture import rig
from thangaball.config import settings_match
from thangaball.detector import BallInspector, FrameResult, render_overlay

C = {
    "ok": "#15803d", "ok_bg": "#dcfce7",
    "bad": "#b91c1c", "bad_bg": "#fee2e2",
    "warn": "#b45309", "warn_bg": "#fef3c7",
    "idle": "#475569", "idle_bg": "#e2e8f0",
    "ink": "#0f172a", "muted": "#64748b",
    "line": "#e2e8f0", "panel": "#ffffff", "bg": "#f1f5f9",
    "accent": "#2563eb", "accent_hover": "#1d4ed8",
}

QSS = f"""
QWidget {{ background: {C['bg']}; color: {C['ink']}; font-family: "Inter", "Segoe UI", sans-serif; font-size: 13px; }}
QFrame#panel {{ background: {C['panel']}; border: 1px solid {C['line']}; border-radius: 10px; }}
QFrame#metric {{ background: #f8fafc; border: 1px solid {C['line']}; border-radius: 8px; }}
QLabel#h {{ font-size: 11px; font-weight: 700; color: {C['muted']}; letter-spacing: 0.8px; background: transparent; }}
QLabel#big {{ font-size: 22px; font-weight: 800; color: {C['ink']}; background: transparent; }}
QLabel#kv_k {{ font-size: 11px; font-weight: 600; color: {C['muted']}; background: transparent; }}
QLabel#kv_v {{ font-size: 13px; font-weight: 700; color: {C['ink']}; background: transparent; }}
QLabel {{ background: transparent; }}
QPushButton {{
    background: {C['panel']}; color: {C['ink']}; border: 1px solid #cbd5e1;
    border-radius: 7px; padding: 8px 14px; font-weight: 600;
}}
QPushButton:hover {{ border-color: {C['accent']}; background: #f8fafc; }}
QPushButton:disabled {{ color: #94a3b8; background: #f1f5f9; border-color: {C['line']}; }}
QPushButton#primary {{
    background: {C['accent']}; color: white; border: none;
    font-size: 15px; font-weight: 700; padding: 11px 18px;
}}
QPushButton#primary:hover {{ background: {C['accent_hover']}; }}
QPushButton#primary:disabled {{ background: #93c5fd; color: #eff6ff; }}
QPushButton#danger {{ color: {C['bad']}; border-color: #fca5a5; background: #fff5f5; }}
QPushButton#danger:hover {{ background: {C['bad_bg']}; }}
QPushButton#danger:disabled {{ color: #cbd5e1; border-color: {C['line']}; background: #f8fafc; }}
QPushButton#toggle {{ padding: 4px 12px; font-size: 12px; border-radius: 6px; }}
QPushButton#toggle:checked {{ background: #dbeafe; border-color: {C['accent']}; color: {C['accent_hover']}; }}
QLineEdit, QComboBox {{
    background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px 10px;
}}
QLineEdit:focus, QComboBox:focus {{ border-color: {C['accent']}; }}
QTableWidget {{
    background: #ffffff; alternate-background-color: #f8fafc;
    border: 1px solid {C['line']}; border-radius: 6px; gridline-color: #f1f5f9;
}}
QTableWidget::item:selected {{ background: #dbeafe; color: {C['ink']}; }}
QHeaderView::section {{
    background: #f8fafc; color: {C['muted']}; border: none;
    border-bottom: 1px solid {C['line']}; padding: 6px 8px; font-size: 11px; font-weight: 700;
}}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{
    min-width: 130px; padding: 9px 22px; background: #e2e8f0; color: {C['idle']}; border: none;
    border-top-left-radius: 8px; border-top-right-radius: 8px; margin-right: 4px;
}}
QTabBar::tab:selected {{ background: {C['panel']}; color: {C['ink']}; }}
"""


# ============================================================================= helpers
def to_pixmap(rgb: np.ndarray) -> QtGui.QPixmap:
    rgb = np.ascontiguousarray(rgb[:, :, :3])
    h, w = rgb.shape[:2]
    return QtGui.QPixmap.fromImage(QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888).copy())


def overlay(res: FrameResult, size: int = 300) -> np.ndarray | None:
    if res is None or res.crop is None or res.amap is None:
        return None
    return render_overlay(res.crop, res.amap, res.threshold, res.hot_xy, size=size)


def pill(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(f"● {text}")
    lab.setStyleSheet(
        f"background: {C['idle_bg']}; color: {C['idle']}; border-radius: 11px; "
        "padding: 4px 10px; font-size: 12px; font-weight: 600;")
    return lab


def set_pill(lab: QtWidgets.QLabel, state: bool | None, text: str, tip: str = "") -> None:
    fg, bg = {
        True: (C["ok"], C["ok_bg"]),
        False: (C["bad"], C["bad_bg"]),
        None: (C["warn"], C["warn_bg"]),
    }.get(state, (C["idle"], C["idle_bg"]))
    lab.setText(f"● {text}")
    lab.setStyleSheet(
        f"background: {bg}; color: {fg}; border-radius: 11px; "
        "padding: 4px 10px; font-size: 12px; font-weight: 600;")
    lab.setToolTip(tip)


def panel(title: str | None = None) -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
    f = QtWidgets.QFrame()
    f.setObjectName("panel")
    lay = QtWidgets.QVBoxLayout(f)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(10)
    if title:
        h = QtWidgets.QLabel(title.upper())
        h.setObjectName("h")
        lay.addWidget(h)
    return f, lay


# ============================================================================= live view
class LiveView(QtWidgets.QLabel):
    """Shows cam.last with the expected ball circle (from framing calibration)."""

    clarity = QtCore.pyqtSignal(float, float)

    def __init__(self, cam, radius_frac: float | None):
        super().__init__()
        self.cam, self.radius_frac = cam, radius_frac
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(360, 360)
        self.setStyleSheet("background: #0b1120; border-radius: 8px; color: #94a3b8;")
        self.setText("Waiting for camera...")
        self._t = None
        self._n = 0
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(50)

    def refresh(self):
        with self.cam.cond:
            last = self.cam.last
        if last is None or last[0] == self._t:
            return
        self._t, a = last
        h, w = a.shape[:2]
        pix = to_pixmap(a)
        p = QtGui.QPainter(pix)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor(34, 197, 94, 210), max(2, w // 320)))
        p.drawLine(int(w / 2 - 14), int(h / 2), int(w / 2 + 14), int(h / 2))
        p.drawLine(int(w / 2), int(h / 2 - 14), int(w / 2), int(h / 2 + 14))
        if self.radius_frac:
            r = self.radius_frac * w
            p.drawEllipse(QtCore.QPointF(w / 2, h / 2), r, r)
        p.end()
        tgt = self.size() - QtCore.QSize(4, 4)
        self.setPixmap(pix.scaled(tgt, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        self._n += 1
        if self._n % 10 == 0:
            r = int((self.radius_frac or 0.25) * w * 0.75)
            patch = a[max(0, h // 2 - r):h // 2 + r, max(0, w // 2 - r):w // 2 + r]
            if patch.size:
                self.clarity.emit(rig.sharpness(patch), float(patch.mean()))


# ============================================================================= workers
class Task(QtCore.QThread):
    """Run a camera/setup operation off the GUI thread."""

    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception as e:                                         # noqa: BLE001
            self.failed.emit(str(e))


class InspectWorker(QtCore.QThread):
    status = QtCore.pyqtSignal(str)
    captured = QtCore.pyqtSignal(int, int)       # captured_count, expected_count
    picture = QtCore.pyqtSignal(object)            # FrameResult
    finished_ball = QtCore.pyqtSignal(dict)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, cam, rotor, insp: BallInspector, opts: dict,
                 abort_event: threading.Event | None = None):
        super().__init__()
        self.cam, self.rotor, self.insp, self.opts = cam, rotor, insp, opts
        self._abort = False
        self._abort_event = abort_event or threading.Event()

    def abort(self):
        self._abort = True
        self._abort_event.set()

    def _is_aborted(self) -> bool:
        return self._abort or self._abort_event.is_set()

    def _sim_pictures(self, out: str, max_precision: bool = False):
        """SimCamera replay when running offline without hardware rotor."""
        n = rig.expected_pictures(self.opts["step"])
        pics = []
        imgs = getattr(self.cam, "images", [])
        per_axis = n // 2
        for i in range(n):
            if self._is_aborted():
                break
            if max_precision:
                self.cam.recalibrate_frame(timeout_s=5.0, should_abort=self._is_aborted)
                if self._is_aborted():
                    break
            a = imgs[i % len(imgs)] if imgs else self.cam.frame_after(rig.now_ns(), should_abort=self._is_aborted)[1]
            axis = "X" if i < per_axis else "Y"
            deg = (i % per_axis) * self.opts["step"]
            name = f"{i:03d}_{axis}_{deg:05.1f}.jpg"
            cv2.imwrite(os.path.join(out, name), cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
            pics.append((i, axis, deg, a, name))
            self.captured.emit(len(pics), n)
        return pics, [[p[0], p[1], p[2], p[4], "", "", "", ""] for p in pics], 0.0

    def run(self):
        out = Path(self.opts["out"]) / datetime.now().strftime("%Y%m%d_%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        expected = rig.expected_pictures(self.opts["step"])
        cap_count = [0]

        def on_cap(_p=None):
            cap_count[0] += 1
            self.captured.emit(cap_count[0], expected)

        try:
            self.insp.reset()
            self.status.emit("Capturing 360° X + Y scan...")
            if self.rotor is None:
                pics, rows, cap_s = self._sim_pictures(
                    str(out), max_precision=(self.opts.get("scan_mode") == "max_precision"))
            elif self.opts.get("scan_mode") == "max_precision":
                pics, rows, cap_s = rig.max_precision_scan(
                    self.rotor, self.cam, str(out), self.opts["step"],
                    log=lambda _m: None,
                    on_picture=on_cap,
                    on_status=self.status.emit,
                    should_abort=self._is_aborted,
                    per_frame_timeout=5.0,
                )
            elif self.opts.get("scan_mode") == "stop" or self.opts.get("stop_mode"):
                def on_stop_pic(p):
                    on_cap(p)
                    self.status.emit(f"Capturing {p[1]} {p[2]:.0f}° ({p[0] + 1})")

                pics, rows, cap_s = rig.stop_scan(
                    self.rotor, self.cam, str(out), self.opts["step"],
                    log=lambda _m: None,
                    on_picture=on_stop_pic,
                    should_abort=self._is_aborted,
                )
            else:
                def on_fast_mark(n, ax, d):
                    self.captured.emit(n, expected)
                    self.status.emit(f"Capturing {ax} {d:.0f}° ({n})")

                pics, rows, cap_s, _ = rig.fast_scan(
                    self.rotor, self.cam, str(out), self.opts["step"], self.opts.get("speed"),
                    log=lambda _m: None,
                    on_mark=on_fast_mark,
                    should_abort=self._is_aborted,
                )
            settings = self.cam.settings()
            rig.write_frames_csv(str(out), rows, settings)
            t1 = time.monotonic()
            results = []
            total = len(pics)
            for idx, axis, deg, a, name in pics:
                if self._is_aborted():
                    break
                self.status.emit(f"Inspecting frame {len(results) + 1}/{total}...")
                r = self.insp.inspect_frame(a, {"index": idx, "axis": axis, "ball_deg": deg, "file": name})
                results.append(r)
                self.picture.emit(r)
            aborted = self._is_aborted()
            verdict = self.insp.ball_verdict(results, expected)
            if aborted:
                verdict.update(verdict="REWORK", reason="ABORTED by operator")
            proc_s = time.monotonic() - t1
            worst = results[verdict["worst_index"]] if verdict.get("worst_index") is not None else None
            ov = overlay(worst, 448) if (worst and not aborted) else None
            if ov is not None:
                cv2.imwrite(str(out / "worst_overlay.jpg"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
            with open(out / "inspection.csv", "w", newline="") as f:
                rows_ = [r.as_row() for r in results]
                if rows_:
                    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows_ for k in r)))
                    w.writeheader()
                    w.writerows(rows_)
            if not aborted and pics:
                rig.contact_sheet([[str(out / p[4]) for p in pics if p[1] == ax] for ax in ("X", "Y")],
                                  str(out / "sheet.jpg"))
            if verdict["verdict"] == "OK":
                for p in pics:
                    try:
                        os.remove(out / p[4])
                    except OSError:
                        pass
            verdict.update({
                "run_dir": str(out), "capture_s": round(cap_s, 2), "processing_s": round(proc_s, 2),
                "total_s": round(time.monotonic() - t0, 2), "camera_settings": settings,
                "worst_overlay": ov, "worst_result": worst, "results": results,
            })
            meta = {k: v for k, v in verdict.items() if k not in ("worst_overlay", "worst_result", "results")}
            meta.update(ball_id=self.opts["ball_id"], batch_id=self.opts["batch_id"],
                        model=self.insp.manifest.get("name"), model_sha=self.insp.manifest.get("stats_sha256"))
            (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
            self.finished_ball.emit(verdict)
        except Exception as e:                                         # noqa: BLE001
            self.failed.emit(str(e))


# ============================================================================= window
class Dashboard(QtWidgets.QMainWindow):
    def __init__(self, cam, rotor, args, cfg: dict):
        super().__init__()
        self.cam, self.rotor, self.args, self.cfg = cam, rotor, args, cfg
        self.insp: BallInspector | None = None
        self.worker: InspectWorker | None = None
        self.task: Task | None = None
        self.batch_id = datetime.now().strftime("B%Y%m%d-%H%M")
        self.ball_no = 0
        self.counts = {"inspected": 0, "OK": 0, "REWORK": 0}
        self._results: list[FrameResult] = []
        self._cam_ready = isinstance(cam, rig.SimCamera)
        self._busy = False
        self._abort_event = threading.Event()
        self._inspect_t0 = 0.0
        self._inspect_expected = 38
        self._inspect_timer = QtCore.QTimer(self)
        self._inspect_timer.timeout.connect(self._tick_inspect_timer)
        self._last_flicker: dict | None = None
        self.last_run: str | None = None

        self.setWindowTitle("ThangaBalls · Live Inspection")
        self.setStyleSheet(QSS)
        self.resize(1320, 820)
        self._build()
        self._load_model()
        self._refresh_lights()
        self._init_camera()

    # ------------------------------------------------------------------ layout
    def _build(self):
        root_w = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(root_w)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)
        self.setCentralWidget(root_w)

        # Header bar
        top = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("ThangaBalls · Live Inspection")
        title.setStyleSheet("font-size: 19px; font-weight: 800; letter-spacing: -0.3px;")
        top.addWidget(title)
        top.addStretch(1)
        self.p_cam = pill("Camera")
        self.p_rotor = pill("Rotor")
        self.p_model = pill("Model")
        self.p_warn = pill("")
        self.p_warn.setVisible(False)
        for lab in (self.p_cam, self.p_rotor, self.p_model, self.p_warn):
            top.addSpacing(8)
            top.addWidget(lab)
        root.addLayout(top)

        tabs = QtWidgets.QTabWidget()
        tabs.tabBar().setFocusPolicy(QtCore.Qt.NoFocus)
        root.addWidget(tabs, 1)
        tabs.addTab(self._live_tab(), "Live Inspection")
        tabs.addTab(self._frames_tab(), "Frames / Setup")

    def _live_tab(self):
        w = QtWidgets.QWidget()
        body = QtWidgets.QHBoxLayout(w)
        body.setContentsMargins(0, 10, 0, 0)
        body.setSpacing(12)

        # Left column: Live camera feed + compact telemetry
        lf, ll = panel("Live Camera")
        self.live = LiveView(self.cam, self.cfg.get("ball_radius_frac"))
        ll.addWidget(self.live, 1)
        self.status = QtWidgets.QLabel("Initializing camera...")
        self.status.setStyleSheet(f"color: {C['muted']}; font-weight: 600;")
        ll.addWidget(self.status)
        self.telemetry = QtWidgets.QLabel("Sharpness — · Brightness — · Exp — · Gain — · Focus —")
        self.telemetry.setStyleSheet(f"color: {C['muted']}; font-size: 11px;")
        ll.addWidget(self.telemetry)
        self.live.clarity.connect(self._on_clarity)
        body.addWidget(lf, 5)

        # Right column: Verdict + Batch/Controls + Recent balls
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(12)
        body.addLayout(right, 6)

        # Verdict card
        vf, vl = panel("Last Ball")
        self.v_bar = QtWidgets.QFrame()
        self.v_bar.setMinimumHeight(76)
        vbl = QtWidgets.QHBoxLayout(self.v_bar)
        vbl.setContentsMargins(16, 8, 16, 8)
        vbl.setSpacing(14)
        self.v_badge = QtWidgets.QLabel("READY")
        self.v_badge.setAlignment(QtCore.Qt.AlignCenter)
        vbl.addWidget(self.v_badge, 1)

        self.v_inspect_meta = QtWidgets.QWidget()
        self.v_inspect_meta.setStyleSheet("background: transparent;")
        iml = QtWidgets.QVBoxLayout(self.v_inspect_meta)
        iml.setContentsMargins(0, 0, 0, 0)
        iml.setSpacing(2)
        self.v_cap_lbl = QtWidgets.QLabel("Frames captured: 0 / 38")
        self.v_cap_lbl.setStyleSheet(
            f"color: {C['warn']}; font-size: 13px; font-weight: 700; background: transparent;")
        self.v_timer_lbl = QtWidgets.QLabel("Timer: 0.0 s")
        self.v_timer_lbl.setStyleSheet(
            f"color: {C['warn']}; font-size: 13px; font-weight: 700; background: transparent;")
        iml.addWidget(self.v_cap_lbl)
        iml.addWidget(self.v_timer_lbl)
        self.v_inspect_meta.setVisible(False)
        vbl.addWidget(self.v_inspect_meta)

        self._badge("READY", "idle")
        vl.addWidget(self.v_bar)
        self.v_reason = QtWidgets.QLabel("Place a ball and press Inspect Ball.")
        self.v_reason.setWordWrap(True)
        self.v_reason.setStyleSheet("font-size: 14px; font-weight: 700;")
        vl.addWidget(self.v_reason)

        vrow = QtWidgets.QHBoxLayout()
        vrow.setSpacing(14)
        self.v_thumb = QtWidgets.QLabel("No scan yet")
        self.v_thumb.setFixedSize(168, 168)
        self.v_thumb.setStyleSheet(f"background: #f8fafc; border: 1px solid {C['line']}; border-radius: 8px; color: {C['muted']};")
        self.v_thumb.setAlignment(QtCore.Qt.AlignCenter)
        vrow.addWidget(self.v_thumb)

        mgrid = QtWidgets.QGridLayout()
        mgrid.setSpacing(8)
        self.vm = {}
        for idx, (key, label) in enumerate((
            ("angle", "WORST ANGLE"),
            ("ratio", "SCORE / THRESHOLD"),
            ("flagged", "FRAMES FLAGGED"),
            ("cycle", "CYCLE TIME"),
        )):
            card = QtWidgets.QFrame()
            card.setObjectName("metric")
            cl = QtWidgets.QVBoxLayout(card)
            cl.setContentsMargins(10, 8, 10, 8)
            cl.setSpacing(2)
            hk = QtWidgets.QLabel(label)
            hk.setObjectName("kv_k")
            hv = QtWidgets.QLabel("—")
            hv.setObjectName("kv_v")
            cl.addWidget(hk)
            cl.addWidget(hv)
            mgrid.addWidget(card, idx // 2, idx % 2)
            self.vm[key] = hv
        vrow.addLayout(mgrid, 1)
        vl.addLayout(vrow)
        right.addWidget(vf)

        # Batch + Action controls card
        bf, bl = panel("Batch & Control")
        brow = QtWidgets.QHBoxLayout()
        brow.addWidget(QtWidgets.QLabel("Batch ID"))
        self.e_batch = QtWidgets.QLineEdit(self.batch_id)
        brow.addWidget(self.e_batch, 1)
        b_new = QtWidgets.QPushButton("New Batch")
        b_new.clicked.connect(self._new_batch)
        b_exp = QtWidgets.QPushButton("Export CSV")
        b_exp.clicked.connect(self._export)
        brow.addWidget(b_new)
        brow.addWidget(b_exp)
        bl.addLayout(brow)

        krow = QtWidgets.QHBoxLayout()
        krow.setSpacing(8)
        self.k = {}
        for key, label in (("inspected", "INSPECTED"), ("OK", "OK"), ("REWORK", "REWORK"),
                           ("pct", "REWORK %"), ("cycle", "LAST CYCLE")):
            tile = QtWidgets.QFrame()
            tile.setObjectName("metric")
            tl = QtWidgets.QVBoxLayout(tile)
            tl.setContentsMargins(10, 8, 10, 8)
            tl.setSpacing(2)
            h = QtWidgets.QLabel(label)
            h.setObjectName("h")
            v = QtWidgets.QLabel("—")
            v.setObjectName("big")
            tl.addWidget(h)
            tl.addWidget(v)
            krow.addWidget(tile, 1)
            self.k[key] = v
        bl.addLayout(krow)

        acts = QtWidgets.QHBoxLayout()
        acts.setSpacing(10)
        self.b_go = QtWidgets.QPushButton("Inspect Ball")
        self.b_go.setObjectName("primary")
        self.b_go.setEnabled(False)
        self.b_go.clicked.connect(self.start)
        self.b_stop = QtWidgets.QPushButton("Stop")
        self.b_stop.setObjectName("danger")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self.stop)
        acts.addWidget(self.b_go, 3)
        acts.addWidget(self.b_stop, 1)
        bl.addLayout(acts)
        right.addWidget(bf)

        # Recent balls card
        hf, hl = panel("Recent Balls")
        self.t_recent = QtWidgets.QTableWidget(0, 5)
        self.t_recent.setAlternatingRowColors(True)
        self.t_recent.setHorizontalHeaderLabels(["Time", "Ball ID", "Verdict", "Reason", "Score / Thr"])
        self.t_recent.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        self.t_recent.setColumnWidth(0, 76)
        self.t_recent.setColumnWidth(1, 185)
        self.t_recent.setColumnWidth(2, 82)
        self.t_recent.setColumnWidth(4, 92)
        self.t_recent.verticalHeader().setVisible(False)
        self.t_recent.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.t_recent.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        hl.addWidget(self.t_recent)
        right.addWidget(hf, 1)
        return w

    def _frames_tab(self):
        w = QtWidgets.QWidget()
        root = QtWidgets.QHBoxLayout(w)
        root.setContentsMargins(0, 10, 0, 0)
        root.setSpacing(12)

        # Minimal setup sidebar (only essential tools)
        sf, sl = panel("Rig & Camera Setup")
        sf.setFixedWidth(290)
        sl.addWidget(QtWidgets.QLabel("Scan Mode"))
        self.c_mode = QtWidgets.QComboBox()
        self.c_mode.addItems([
            "Fast scan (~6 s)",
            "Stop-and-shoot (sharpest)",
            "Max precision (per-frame calibrate & light)",
        ])
        sl.addWidget(self.c_mode)

        self.b_cal = QtWidgets.QPushButton("Calibrate Framing")
        self.b_cal.setEnabled(not isinstance(self.cam, rig.SimCamera))
        self.b_cal.clicked.connect(self._run_calibrate)
        self.b_relock = QtWidgets.QPushButton("Re-lock Focus && Exposure")
        self.b_relock.clicked.connect(lambda: self._run_task(
            lambda: self.cam.setup(sweep=False, log=lambda _m: None, should_abort=self._abort_event.is_set),
            "Camera focus & exposure locked"))
        self.b_flicker = QtWidgets.QPushButton("Flicker Test (ball still)")
        self.b_flicker.clicked.connect(self._run_flicker)
        b_open = QtWidgets.QPushButton("Open Last Run Folder")
        b_open.clicked.connect(self._open_run)
        for b in (self.b_cal, self.b_relock, self.b_flicker, b_open):
            sl.addWidget(b)
        sl.addStretch(1)
        root.addWidget(sf)

        # Frame breakdown of the last inspected ball
        pf, pl = panel()
        phead = QtWidgets.QHBoxLayout()
        ph = QtWidgets.QLabel("FRAME BREAKDOWN (LAST BALL)")
        ph.setObjectName("h")
        phead.addWidget(ph)
        phead.addStretch(1)
        self.b_stats = QtWidgets.QPushButton("View Stats")
        self.b_stats.setObjectName("toggle")
        self.b_stats.setCheckable(True)
        self.b_stats.toggled.connect(self._toggle_frame_stats)
        phead.addWidget(self.b_stats)
        pl.addLayout(phead)

        self.stats_bar = QtWidgets.QWidget()
        srow = QtWidgets.QHBoxLayout(self.stats_bar)
        srow.setContentsMargins(0, 0, 0, 0)
        srow.setSpacing(8)
        self.fs = {}
        for key, label, col in (
            ("total", "TOTAL FRAMES", C["ink"]),
            ("good", "GOOD FRAMES", C["ok"]),
            ("defect", "DEFECT FRAMES", C["bad"]),
        ):
            card = QtWidgets.QFrame()
            card.setObjectName("metric")
            cl = QtWidgets.QVBoxLayout(card)
            cl.setContentsMargins(10, 6, 10, 6)
            cl.setSpacing(1)
            hk = QtWidgets.QLabel(label)
            hk.setObjectName("kv_k")
            hv = QtWidgets.QLabel("—")
            hv.setStyleSheet(f"font-size: 18px; font-weight: 800; color: {col}; background: transparent;")
            cl.addWidget(hk)
            cl.addWidget(hv)
            srow.addWidget(card, 1)
            self.fs[key] = hv
        self.stats_bar.setVisible(False)
        pl.addWidget(self.stats_bar)

        self.t_pics = QtWidgets.QTableWidget(0, 7)
        self.t_pics.setAlternatingRowColors(True)
        self.t_pics.setHorizontalHeaderLabels(["#", "Axis", "Deg", "Status", "Score", "Score / Thr", "Suspected"])
        self.t_pics.horizontalHeader().setStretchLastSection(True)
        self.t_pics.verticalHeader().setVisible(False)
        self.t_pics.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.t_pics.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.t_pics.itemSelectionChanged.connect(self._show_picture)
        pl.addWidget(self.t_pics, 1)

        self.e_pic = QtWidgets.QLabel("Select a frame row to view crop and anomaly map.")
        self.e_pic.setFixedHeight(230)
        self.e_pic.setAlignment(QtCore.Qt.AlignCenter)
        self.e_pic.setStyleSheet(f"background: #f8fafc; border: 1px solid {C['line']}; border-radius: 8px; color: {C['muted']};")
        pl.addWidget(self.e_pic)
        root.addWidget(pf, 1)
        return w

    # ------------------------------------------------------------------ state & camera
    def _init_camera(self):
        if isinstance(self.cam, rig.SimCamera):
            self.cam.setup(log=lambda _m: None)
            self._cam_ready = True
            self._update_ready_state()
            return
        self._calibrate_and_reopen(
            status_text="Startup: calibrating framing, focus & exposure...",
            done_text="Ready (calibrated framing, focus & exposure locked)",
            fail_prefix="Startup framing skipped",
        )

    def _on_task_finished(self):
        self._busy = False
        self._update_ready_state()

    def _on_clarity(self, sharp: float, bright: float):
        lk = getattr(self.cam, "locked", {})
        exp = f"{lk['ExposureTime'] / 1000:.2f} ms" if lk.get("ExposureTime") else "—"
        gain = f"{lk['AnalogueGain']:.2f}" if lk.get("AnalogueGain") else "—"
        lens = f"{lk['LensPosition']:.1f} dpt" if lk.get("LensPosition") is not None else "—"
        self.telemetry.setText(
            f"Sharpness: {sharp:.0f}  ·  Brightness: {bright:.0f}/255  ·  "
            f"Exp: {exp}  ·  Gain: {gain}  ·  Focus: {lens}")

    def _badge(self, text: str, kind: str):
        self.v_bar.setStyleSheet(f"background: {C[kind + '_bg']}; border-radius: 8px;")
        show_meta = kind == "warn"
        self.v_badge.setAlignment(
            (QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft) if show_meta else QtCore.Qt.AlignCenter)
        self.v_badge.setText(text)
        self.v_badge.setStyleSheet(
            f"background: transparent; color: {C[kind]}; font-size: 36px; "
            "font-weight: 800; letter-spacing: 2px;")
        self.v_inspect_meta.setVisible(show_meta)

    def _load_model(self):
        try:
            self.insp = BallInspector(self.args.model)
            self.insp.set_expected_radius(self.cfg.get("ball_radius_frac"))
            m = self.insp.manifest
            td = m.get("training_data", {})
            tip = (f"{m.get('name')} · {td.get('good_images')} good images · "
                   f"threshold {self.insp.threshold:.2f}")
            set_pill(self.p_model, True, f"Model: {m.get('name')}", tip)
        except ModuleNotFoundError as e:
            self.insp = None
            set_pill(self.p_model, False, f"Missing pkg: {e.name}", f"Run with .venv/bin/python ({e})")
        except Exception as e:                                         # noqa: BLE001
            self.insp = None
            set_pill(self.p_model, False, "Model error", str(e))

    def _can_inspect(self) -> bool:
        return self.insp is not None and self._cam_ready

    def _update_ready_state(self):
        busy = self._busy or bool(self.worker and self.worker.isRunning())
        can = self._can_inspect() and not busy
        self.b_go.setEnabled(can)
        self.b_stop.setEnabled(busy and not self._abort_event.is_set())
        sim_mode = isinstance(self.cam, rig.SimCamera)
        self.b_cal.setEnabled((not busy) and (not sim_mode))
        self.b_relock.setEnabled(not busy)
        self.b_flicker.setEnabled(not busy)
        if not self.insp:
            self.status.setText("Cannot inspect: model not loaded.")
        elif not self._cam_ready:
            self.status.setText("Initializing camera...")
        elif not busy and self.status.text().startswith(("Initializing", "Focusing")):
            self.status.setText("Ready" if (self.rotor is not None or sim_mode) else "Ready (rotor offline)")

    def _refresh_lights(self):
        set_pill(self.p_cam, self.cam is not None, "Camera", getattr(self.cam, "name", ""))
        sim_mode = isinstance(self.cam, rig.SimCamera)
        if self.rotor is not None:
            set_pill(self.p_rotor, True, "Rotor", getattr(self.rotor, "banner", ""))
        elif sim_mode:
            set_pill(self.p_rotor, None, "Sim Mode", "Running without hardware rotor")
        else:
            set_pill(self.p_rotor, False, "Rotor offline", "Arduino UNO not found on /dev/ttyACM* or /dev/ttyUSB*")

        live = dict(self.cfg)
        live["locked"] = getattr(self.cam, "locked", {})
        trained = (self.insp.manifest.get("training_data", {}).get("camera_settings") if self.insp else None)
        ok, msg = settings_match(live, trained)
        if ok is False:
            set_pill(self.p_warn, False, "Settings drift", msg)
            self.p_warn.setVisible(True)
        elif self._last_flicker and self._last_flicker.get("verdict") == "FLICKER":
            set_pill(self.p_warn, False, "Flicker warning",
                     f"std {self._last_flicker['std']:.2f}, range {self._last_flicker['max'] - self._last_flicker['min']:.1f}")
            self.p_warn.setVisible(True)
        elif not sim_mode and not self.cfg.get("calibrated_at"):
            set_pill(self.p_warn, None, "Uncalibrated", "Run poc_spin_live.py --calibrate with a GOOD ball")
            self.p_warn.setVisible(True)
        else:
            self.p_warn.setVisible(False)

    def _new_batch(self):
        self.batch_id = self.e_batch.text().strip() or datetime.now().strftime("B%Y%m%d-%H%M")
        self.e_batch.setText(self.batch_id)
        self.ball_no = 0
        self.counts = {"inspected": 0, "OK": 0, "REWORK": 0}
        self._update_counts(last_cycle=None)
        self.t_recent.setRowCount(0)
        self._badge("READY", "idle")
        self.v_reason.setText(f"Batch {self.batch_id} started.")

    def _update_counts(self, last_cycle: float | None = None):
        n = self.counts["inspected"]
        self.k["inspected"].setText(str(n))
        self.k["OK"].setText(str(self.counts["OK"]))
        self.k["REWORK"].setText(str(self.counts["REWORK"]))
        self.k["pct"].setText(f"{100 * self.counts['REWORK'] / n:.0f}%" if n else "—")
        if last_cycle is not None:
            self.k["cycle"].setText(f"{last_cycle:.1f} s")
        elif n == 0:
            self.k["cycle"].setText("—")

    # ------------------------------------------------------------------ actions
    def _run_task(self, fn, msg: str):
        if self._busy or (self.worker and self.worker.isRunning()):
            return
        self._abort_event.clear()
        self._busy = True
        self._update_ready_state()
        self.status.setText(f"Running: {msg}...")
        self.task = Task(fn)
        self.task.done.connect(lambda _r: (
            self.status.setText("Stopped by operator." if self._abort_event.is_set() else msg),
            self._refresh_lights(),
        ))
        self.task.failed.connect(lambda e: self.status.setText(
            "Stopped by operator." if self._abort_event.is_set() else f"Failed: {e}"))
        self.task.finished.connect(self._on_task_finished)
        self.task.start()

    def _calibrate_and_reopen(self, status_text: str, done_text: str | None = None,
                              fail_prefix: str = "Calibration failed"):
        if self._busy or (self.worker and self.worker.isRunning()):
            return
        if isinstance(self.cam, rig.SimCamera):
            return
        self._abort_event.clear()
        self._busy = True
        self._update_ready_state()
        self.status.setText(status_text)
        self.live.timer.stop()
        cam_idx = int(getattr(self.args, "camera_index", 0))
        cfg_snapshot = dict(self.cfg)

        def do_cal():
            self.cam.close()
            time.sleep(0.3)
            new_cfg = rig.calibrate_camera(cfg_snapshot, cam_idx, ROOT / "config", log=lambda _m: None,
                                           should_abort=self._abort_event.is_set)
            time.sleep(0.3)
            new_cam = rig.PiCamera(new_cfg, cam_idx)
            new_cam.setup(sweep=False, log=lambda _m: None, should_abort=self._abort_event.is_set)
            return new_cfg, new_cam

        def on_done(res):
            new_cfg, new_cam = res
            self.cfg = new_cfg
            self.cam = new_cam
            self.live.cam = new_cam
            self.live.radius_frac = new_cfg.get("ball_radius_frac")
            self.live._t = None
            self.live._n = 9
            self.live.timer.start(50)
            if self.insp:
                self.insp.set_expected_radius(self.live.radius_frac)
            self._cam_ready = True
            self._refresh_lights()
            if self._abort_event.is_set():
                self.status.setText("Stopped by operator.")
            else:
                self.status.setText(
                    done_text or f"Calibrated: crop {new_cfg['crop']}, ball radius {new_cfg['ball_radius_frac']:.0%}")

        def on_fail(err):
            try:
                self.cam = rig.PiCamera(self.cfg, cam_idx)
                self.cam.setup(sweep=False, log=lambda _m: None, should_abort=self._abort_event.is_set)
                self.live.cam = self.cam
                self.live._t = None
                self.live._n = 9
            except Exception:                                          # noqa: BLE001
                pass
            self.live.timer.start(50)
            self._cam_ready = True
            self._refresh_lights()
            self.status.setText(
                "Stopped by operator." if self._abort_event.is_set() else f"{fail_prefix}: {err}")

        self.task = Task(do_cal)
        self.task.done.connect(on_done)
        self.task.failed.connect(on_fail)
        self.task.finished.connect(self._on_task_finished)
        self.task.start()

    def _run_calibrate(self):
        self._calibrate_and_reopen("Calibrating camera framing (keep ball in nest)...")

    def _run_flicker(self):
        if self._busy or (self.worker and self.worker.isRunning()):
            return
        self._abort_event.clear()
        self._busy = True
        self._update_ready_state()
        self.status.setText("Running flicker test (keep ball still)...")
        n = 15 if isinstance(self.cam, rig.SimCamera) else 100
        self.task = Task(lambda: rig.flicker_test(self.cam, n=n, log=lambda _m: None,
                                                  should_abort=self._abort_event.is_set))

        def on_done(r):
            if self._abort_event.is_set() or r.get("verdict") == "ABORTED":
                self.status.setText("Stopped by operator.")
                return
            self._last_flicker = r
            self.status.setText(
                f"Flicker test: {r['verdict']} (mean {r['mean']}, std {r['std']}, range {r['max'] - r['min']:.1f})")
            self._refresh_lights()

        self.task.done.connect(on_done)
        self.task.failed.connect(lambda e: self.status.setText(f"Flicker test failed: {e}"))
        self.task.finished.connect(self._on_task_finished)
        self.task.start()

    def start(self):
        if self._busy or (self.worker and self.worker.isRunning()) or not self._can_inspect():
            return
        sim_mode = isinstance(self.cam, rig.SimCamera)
        if self.rotor is None and not sim_mode:
            try:
                self.rotor = rig.Rotor(getattr(self.args, "port", None) or rig.find_port())
                self._refresh_lights()
            except Exception as e:                                     # noqa: BLE001
                self.status.setText(f"Rotor not connected: {e}")
                self._refresh_lights()
                return
        if self.e_batch.text().strip() != self.batch_id:
            self._new_batch()
        self.ball_no += 1
        ball_id = f"{self.batch_id}-{self.ball_no:04d}"
        modes = ("fast", "stop", "max_precision")
        opts = {
            "out": getattr(self.args, "out", str(ROOT / "runs")),
            "step": float(getattr(self.args, "step", 20.0)),
            "scan_mode": modes[self.c_mode.currentIndex()],
            "stop_mode": self.c_mode.currentIndex() == 1,
            "speed": getattr(self.args, "speed", None),
            "ball_id": ball_id,
            "batch_id": self.batch_id,
        }
        self._abort_event.clear()
        self._results = []
        self._update_frame_stats()
        self.t_pics.setRowCount(0)
        self.e_pic.clear()
        self.e_pic.setText("Select a frame row to view crop and anomaly map.")
        self._inspect_expected = rig.expected_pictures(opts["step"])
        self._inspect_t0 = time.monotonic()
        self.v_cap_lbl.setText(f"Frames captured: 0 / {self._inspect_expected}")
        self.v_timer_lbl.setText("Timer: 0.0 s")
        self._inspect_timer.start(200)
        self._badge("INSPECTING", "warn")
        self.v_reason.setText(f"Scanning {ball_id}...")
        self.v_thumb.clear()
        self.v_thumb.setText("Scanning...")
        self.b_go.setEnabled(False)
        self.b_cal.setEnabled(False)
        self.b_relock.setEnabled(False)
        self.b_flicker.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.worker = InspectWorker(self.cam, self.rotor, self.insp, opts, abort_event=self._abort_event)
        self.worker.status.connect(self.status.setText)
        self.worker.captured.connect(self._on_captured)
        self.worker.picture.connect(self._on_picture)
        self.worker.finished_ball.connect(lambda v, b=ball_id: self._on_ball(v, b))
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._update_ready_state)
        self.worker.start()

    def _on_captured(self, count: int, expected: int):
        self.v_cap_lbl.setText(f"Frames captured: {count} / {expected}")

    def _tick_inspect_timer(self):
        elapsed = max(0.0, time.monotonic() - self._inspect_t0)
        self.v_timer_lbl.setText(f"Timer: {elapsed:.1f} s")

    def stop(self):
        self._abort_event.set()
        self._inspect_timer.stop()
        if self.worker and self.worker.isRunning():
            self.worker.abort()
            self._badge("STOPPING", "warn")
            self.status.setText("Stopping scan...")
        elif self.task and self.task.isRunning():
            self.status.setText("Stopping task...")
        self.b_stop.setEnabled(False)

    def _toggle_frame_stats(self, checked: bool):
        self.stats_bar.setVisible(checked)
        if checked:
            self._update_frame_stats()

    def _update_frame_stats(self):
        n = len(self._results)
        if n == 0:
            for key in ("total", "good", "defect"):
                self.fs[key].setText("—")
            return
        good = sum(1 for r in self._results if r.status == "OK")
        defect = n - good
        self.fs["total"].setText(str(n))
        self.fs["good"].setText(str(good))
        self.fs["defect"].setText(str(defect))

    def _on_picture(self, r: FrameResult):
        self._results.append(r)
        self._update_frame_stats()
        i = self.t_pics.rowCount()
        self.t_pics.insertRow(i)
        m = r.meta
        vals = [m.get("index", i), m.get("axis", ""), f"{m.get('ball_deg', 0):.0f}", r.status,
                "—" if r.status == "NO_BALL" else f"{r.score:.1f}",
                "—" if r.status == "NO_BALL" else f"{r.ratio:.2f}", r.suspected]
        for j, v in enumerate(vals):
            it = QtWidgets.QTableWidgetItem(str(v))
            if r.status != "OK":
                it.setForeground(QtGui.QColor(C["bad"]))
            self.t_pics.setItem(i, j, it)

    def _show_picture(self):
        rows = self.t_pics.selectionModel().selectedRows() if self.t_pics.selectionModel() else []
        i = rows[0].row() if rows else self.t_pics.currentRow()
        if 0 <= i < len(self._results):
            ov = overlay(self._results[i], 220)
            if ov is not None:
                pair = np.concatenate([cv2.resize(self._results[i].crop, (220, 220)), ov], axis=1)
                self.e_pic.setPixmap(to_pixmap(pair))

    def _on_ball(self, v: dict, ball_id: str):
        self._inspect_timer.stop()
        self.b_stop.setEnabled(False)
        self.b_go.setEnabled(self._can_inspect())
        self.b_cal.setEnabled(not isinstance(self.cam, rig.SimCamera))
        self.b_relock.setEnabled(True)
        self.b_flicker.setEnabled(True)
        ok = v["verdict"] == "OK"
        self._badge(v["verdict"], "ok" if ok else "bad")
        self.v_reason.setText(
            f"{ball_id} · " + (v["reason"] or "no defect found").upper()
            if not ok else f"{ball_id} · No defect found" + (f" ({v['reason']})" if v["reason"] else "")
        )
        if v.get("worst_overlay") is not None:
            self.v_thumb.setPixmap(to_pixmap(cv2.resize(v["worst_overlay"], (168, 168))))
        else:
            self.v_thumb.setText("No preview")
        wm = v.get("worst_meta", {})
        ratio = v.get("worst_ratio")
        self.vm["angle"].setText(f"{wm.get('axis', '—')} {wm.get('ball_deg', 0):.0f}°" if wm else "—")
        self.vm["ratio"].setText(f"{ratio:.2f}×" if ratio is not None else "—")
        self.vm["flagged"].setText(f"{v['pictures_over_threshold']} / {v['pictures']}")
        self.vm["cycle"].setText(f"{v['total_s']:.1f} s")

        self.counts["inspected"] += 1
        self.counts["OK" if ok else "REWORK"] += 1
        self._update_counts(last_cycle=v["total_s"])

        self.t_recent.insertRow(0)
        for j, val in enumerate([f"{datetime.now():%H:%M:%S}", ball_id, v["verdict"], v["reason"] or "—",
                                 "—" if ratio is None else f"{ratio:.2f}×"]):
            it = QtWidgets.QTableWidgetItem(str(val))
            if j == 2:
                it.setForeground(QtGui.QColor(C["ok"] if ok else C["bad"]))
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            self.t_recent.setItem(0, j, it)
        while self.t_recent.rowCount() > 20:
            self.t_recent.removeRow(20)
        self._record(v, ball_id)
        self.last_run = v["run_dir"]
        if v.get("reason") == "ABORTED by operator":
            self.status.setText(f"Stopped by operator · {v['total_s']:.1f} s")
        else:
            self.status.setText(f"Done ({v['verdict']}) · {v['total_s']:.1f} s")

    def _on_failed(self, err: str):
        self._inspect_timer.stop()
        self.b_stop.setEnabled(False)
        self.b_go.setEnabled(self._can_inspect())
        self.b_cal.setEnabled(not isinstance(self.cam, rig.SimCamera))
        self.b_relock.setEnabled(True)
        self.b_flicker.setEnabled(True)
        self._badge("ERROR", "bad")
        self.v_reason.setText(f"Inspection failed: {err}. Treat this ball as REWORK.")
        self.status.setText(f"Error: {err}")

    def _batch_csv(self) -> Path:
        p = ROOT / "reports" / "batches" / f"{self.batch_id}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _record(self, v: dict, ball_id: str):
        """Traceability: one row per ball, appended to reports/batches/<batch>.csv."""
        lk = v.get("camera_settings", {}).get("locked", {})
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"), "batch_id": self.batch_id,
            "ball_id": ball_id, "verdict": v["verdict"], "reason": v["reason"],
            "worst_score_over_threshold": v.get("worst_ratio"), "threshold": round(v["threshold"], 3),
            "pictures": v["pictures"], "pictures_over_threshold": v["pictures_over_threshold"],
            "pictures_without_ball": v["pictures_without_ball"], "capture_s": v["capture_s"],
            "processing_s": v["processing_s"], "total_s": v["total_s"],
            "model": self.insp.manifest.get("name"), "model_sha256": self.insp.manifest.get("stats_sha256", "")[:12],
            "exposure_us": lk.get("ExposureTime"), "gain": lk.get("AnalogueGain"),
            "lens_dpt": lk.get("LensPosition"), "run_dir": v["run_dir"],
        }
        p = self._batch_csv()
        new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def _export(self):
        src = self._batch_csv()
        if not src.exists():
            self.status.setText("Nothing to export yet for this batch.")
            return
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export batch report", str(Path.home() / src.name),
                                                       "CSV (*.csv)")
        if dst:
            shutil.copy(src, dst)
            self.status.setText(f"Exported {dst}")

    def _open_run(self):
        if self.last_run:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.last_run))
        else:
            self.status.setText("No scan run yet in this session.")

    def closeEvent(self, e):
        self._abort_event.set()
        self._inspect_timer.stop()
        if self.task and self.task.isRunning():
            self.task.wait(2000)
        if self.worker and self.worker.isRunning():
            self.worker.abort()
            self.worker.wait(3000)
        self.live.timer.stop()
        if self.cam:
            self.cam.close()
        super().closeEvent(e)


def launch(cam, args, cfg) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rotor = None
    if not getattr(args, "no_rotor", False):
        try:
            rotor = rig.Rotor(args.port or rig.find_port())
        except Exception as e:                                         # noqa: BLE001
            print(f"[WARN] rotor not connected: {e}")
    win = Dashboard(cam, rotor, args, cfg)
    win.show()
    try:
        return app.exec_()
    finally:
        if rotor:
            rotor.close()
