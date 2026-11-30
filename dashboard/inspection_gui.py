#!/usr/bin/env python3
"""ThangaBalls operator dashboard (PyQt5).

OPERATOR tab - only what the client asked for:
    live view, OK / REWORK verdict with the reason, worst picture with heatmap, batch and ball ID,
    batch counters, cycle time vs the 21 balls/min target, recent balls, status lights.
ENGINEERING tab - setup and diagnosis:
    focus, exposure re-lock, flicker test, scan mode, per-picture scores of the last ball, system log.

Every ball is appended to reports/batches/<batch>.csv (traceability). Pictures of REWORK balls are
kept in runs/<time>/; pictures of OK balls are deleted after inspection unless "keep pictures" is on
(the contact sheet, worst-picture overlay and records are always kept).

Launched by poc_spin_live.py (not run directly).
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
from typing import Any

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from capture import rig
from thangaball.config import settings_match
from thangaball.detector import BallInspector, FrameResult

ROOT = Path(__file__).resolve().parents[1]
FULL_MACHINE_TARGET = 21.0          # balls / minute (client requirement, full machine)

C = {"ok": "#1f7a45", "ok_bg": "#e3f4e9", "bad": "#b3261e", "bad_bg": "#fbe4e2", "warn": "#9a6700",
     "warn_bg": "#fff4d6", "idle": "#5b6470", "idle_bg": "#eef0f3", "ink": "#16191d", "muted": "#5b6470",
     "line": "#d9dde3", "panel": "#ffffff", "bg": "#f4f5f7", "accent": "#1d4ed8"}

QSS = f"""
QWidget {{ background: {C['bg']}; color: {C['ink']}; font-size: 13px; }}
QFrame#panel {{ background: {C['panel']}; border: 1px solid {C['line']}; border-radius: 6px; }}
QLabel#h {{ font-size: 11px; font-weight: 600; color: {C['muted']}; letter-spacing: 1px; background: transparent; }}
QLabel#big {{ font-size: 22px; font-weight: 700; background: transparent; }}
QLabel {{ background: transparent; }}
QPushButton {{ background: {C['panel']}; border: 1px solid {C['line']}; border-radius: 5px; padding: 7px 14px; }}
QPushButton:hover {{ border-color: {C['accent']}; }}
QPushButton:disabled {{ color: #a0a6ae; }}
QPushButton#primary {{ background: {C['accent']}; color: white; border: none; font-size: 16px; font-weight: 700; padding: 12px; }}
QPushButton#primary:disabled {{ background: #9fb3e6; }}
QPushButton#danger {{ color: {C['bad']}; }}
QLineEdit, QComboBox, QDoubleSpinBox {{ background: white; border: 1px solid {C['line']}; border-radius: 4px; padding: 5px; }}
QTableWidget {{ background: white; border: 1px solid {C['line']}; gridline-color: {C['line']}; }}
QHeaderView::section {{ background: {C['idle_bg']}; border: none; border-bottom: 1px solid {C['line']}; padding: 5px; font-weight: 600; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ padding: 8px 18px; background: {C['idle_bg']}; border: 1px solid {C['line']}; border-bottom: none;
               border-top-left-radius: 5px; border-top-right-radius: 5px; margin-right: 2px; }}
QTabBar::tab:selected {{ background: white; font-weight: 600; }}
QPlainTextEdit {{ background: white; border: 1px solid {C['line']}; font-family: monospace; font-size: 12px; }}
"""


# ============================================================================= helpers
def to_pixmap(rgb: np.ndarray) -> QtGui.QPixmap:
    rgb = np.ascontiguousarray(rgb[:, :, :3])
    h, w = rgb.shape[:2]
    return QtGui.QPixmap.fromImage(QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888).copy())


def overlay(res: FrameResult, size: int = 300) -> np.ndarray | None:
    if res is None or res.crop is None or res.amap is None:
        return None
    thr = res.threshold
    norm = np.clip(res.amap / (2 * thr) * 255, 0, 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    vis = res.crop.copy()
    m = res.amap > 0
    vis[m] = (0.55 * vis[m] + 0.45 * heat[m]).astype(np.uint8)
    cont, _ = cv2.findContours((res.amap >= thr).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cont, -1, (255, 255, 255), 1)
    if res.hot_xy:
        cv2.circle(vis, res.hot_xy, 9, (255, 0, 255), 2)
    return cv2.resize(vis, (size, size), interpolation=cv2.INTER_LINEAR)


def light(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(f"● {text}")
    lab.setStyleSheet(f"color: {C['idle']}; font-weight: 600;")
    return lab


def set_light(lab: QtWidgets.QLabel, state: str | None, text: str, tip: str = "") -> None:
    col = {True: C["ok"], False: C["bad"], None: C["warn"]}.get(state, C["idle"])
    lab.setText(f"● {text}")
    lab.setStyleSheet(f"color: {col}; font-weight: 600;")
    lab.setToolTip(tip)


def panel(title: str | None = None) -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
    f = QtWidgets.QFrame()
    f.setObjectName("panel")
    lay = QtWidgets.QVBoxLayout(f)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(8)
    if title:
        h = QtWidgets.QLabel(title.upper())
        h.setObjectName("h")
        lay.addWidget(h)
    return f, lay


# ============================================================================= live view
class LiveView(QtWidgets.QLabel):
    """Shows cam.last with the expected ball circle (from the framing calibration)."""

    clarity = QtCore.pyqtSignal(float, float)

    def __init__(self, cam, radius_frac: float | None):
        super().__init__()
        self.cam, self.radius_frac = cam, radius_frac
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(360, 360)
        self.setStyleSheet(f"background: #111; border-radius: 6px; color: {C['muted']};")
        self.setText("waiting for camera...")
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
        p.setPen(QtGui.QPen(QtGui.QColor(40, 200, 120, 220), max(2, w // 300)))
        p.drawLine(int(w / 2 - 14), int(h / 2), int(w / 2 + 14), int(h / 2))
        p.drawLine(int(w / 2), int(h / 2 - 14), int(w / 2), int(h / 2 + 14))
        if self.radius_frac:
            r = self.radius_frac * w
            p.drawEllipse(QtCore.QPointF(w / 2, h / 2), r, r)
        p.end()
        tgt = self.size() - QtCore.QSize(4, 4)
        self.setPixmap(pix.scaled(tgt, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        self._n += 1
        if self._n % 10 == 0:          # clarity on a centred disc (cheap; ball is centred after calibration)
            r = int((self.radius_frac or 0.25) * w * 0.75)
            patch = a[max(0, h // 2 - r):h // 2 + r, max(0, w // 2 - r):w // 2 + r]
            if patch.size:
                self.clarity.emit(rig.sharpness(patch), float(patch.mean()))


# ============================================================================= workers
class Task(QtCore.QThread):
    """Run a function off the GUI thread."""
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
    log = QtCore.pyqtSignal(str)
    picture = QtCore.pyqtSignal(object)            # FrameResult
    finished_ball = QtCore.pyqtSignal(dict)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, cam, rotor, insp: BallInspector, opts: dict):
        super().__init__()
        self.cam, self.rotor, self.insp, self.opts = cam, rotor, insp, opts
        self._abort = False

    def abort(self):
        self._abort = True

    def _sim_pictures(self, out: str):
        """No rotor: take the camera's pictures in order (test mode)."""
        n = rig.expected_pictures(self.opts["step"])
        pics = []
        imgs = getattr(self.cam, "images", [])
        per_axis = n // 2
        for i in range(n):
            a = imgs[i % len(imgs)] if imgs else self.cam.frame_after(rig.now_ns())[1]
            axis = "X" if i < per_axis else "Y"
            deg = (i % per_axis) * self.opts["step"]
            name = f"{i:03d}_{axis}_{deg:05.1f}.jpg"
            cv2.imwrite(os.path.join(out, name), cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
            pics.append((i, axis, deg, a, name))
        return pics, [[p[0], p[1], p[2], p[4], "", "", "", ""] for p in pics], 0.0

    def run(self):
        out = Path(self.opts["out"]) / datetime.now().strftime("%Y%m%d_%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        try:
            self.status.emit("Capturing...")
            frames_all = []
            if self.rotor is None:
                pics, rows, cap_s = self._sim_pictures(str(out))
            elif self.opts["stop_mode"]:
                pics, rows, cap_s = rig.stop_scan(self.rotor, self.cam, str(out), self.opts["step"],
                                                  log=self.log.emit, should_abort=lambda: self._abort)
            else:
                pics, rows, cap_s, frames_all = rig.fast_scan(
                    self.rotor, self.cam, str(out), self.opts["step"], self.opts.get("speed"), log=self.log.emit,
                    on_mark=lambda n, ax, d: self.status.emit(f"Capturing {ax} {d:.0f}°  ({n})"),
                    should_abort=lambda: self._abort)
            settings = self.cam.settings()
            rig.write_frames_csv(str(out), rows, settings)
            t1 = time.monotonic()
            self.status.emit(f"Inspecting {len(pics)} pictures...")
            results = []
            for idx, axis, deg, a, name in pics:
                r = self.insp.inspect_frame(a, {"index": idx, "axis": axis, "ball_deg": deg, "file": name})
                results.append(r)
                self.picture.emit(r)
                if self._abort:
                    break
            verdict = self.insp.ball_verdict(results, rig.expected_pictures(self.opts["step"]))
            if self._abort:
                verdict.update(verdict="REWORK", reason="ABORTED by operator")
            proc_s = time.monotonic() - t1
            worst = results[verdict["worst_index"]] if verdict.get("worst_index") is not None else None
            ov = overlay(worst, 448) if worst else None
            if ov is not None:
                cv2.imwrite(str(out / "worst_overlay.jpg"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
            with open(out / "inspection.csv", "w", newline="") as f:
                rows_ = [r.as_row() for r in results]
                if rows_:
                    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows_ for k in r)))
                    w.writeheader()
                    w.writerows(rows_)
            rig.contact_sheet([[str(out / p[4]) for p in pics if p[1] == ax] for ax in ("X", "Y")],
                              str(out / "sheet.jpg"))
            if self.opts.get("save_video") and frames_all:
                rig.save_video(frames_all, str(out / "spin.mp4"), self.cam.fps)
            if verdict["verdict"] == "OK" and not self.opts.get("keep_pictures"):
                for p in pics:
                    try:
                        os.remove(out / p[4])
                    except OSError:
                        pass
            verdict.update({"run_dir": str(out), "capture_s": round(cap_s, 2), "processing_s": round(proc_s, 2),
                            "total_s": round(time.monotonic() - t0, 2), "camera_settings": settings,
                            "worst_overlay": ov, "worst_result": worst, "results": results})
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
        self.cycle_times: list[tuple[float, float]] = []          # (finish time, cycle s)
        self.setWindowTitle("ThangaBalls · Ball Inspection (PoC)")
        self.setStyleSheet(QSS)
        self.resize(1360, 860)
        self._build()
        self._load_model()
        self._refresh_lights()

    # ------------------------------------------------------------------ layout
    def _build(self):
        tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(tabs)
        tabs.addTab(self._operator_tab(), "Operator")
        tabs.addTab(self._engineering_tab(), "Engineering")

    def _operator_tab(self):
        w = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(w)
        root.setContentsMargins(14, 12, 14, 12)
        # status bar
        top = QtWidgets.QHBoxLayout()
        t = QtWidgets.QLabel("ThangaBalls · Ball Inspection")
        t.setStyleSheet("font-size: 18px; font-weight: 700;")
        top.addWidget(t)
        top.addStretch(1)
        self.l_cam, self.l_rotor = light("Camera"), light("Rotor")
        self.l_model, self.l_settings = light("Model"), light("Camera settings")
        for lab in (self.l_cam, self.l_rotor, self.l_model, self.l_settings):
            top.addSpacing(16)
            top.addWidget(lab)
        root.addLayout(top)

        body = QtWidgets.QHBoxLayout()
        root.addLayout(body, 1)
        # left: live view
        lf, ll = panel("Live view")
        self.live = LiveView(self.cam, self.cfg.get("ball_radius_frac"))
        ll.addWidget(self.live, 1)
        body.addWidget(lf, 5)

        # right column
        right = QtWidgets.QVBoxLayout()
        body.addLayout(right, 4)
        vf, vl = panel("Last ball")
        self.v_badge = QtWidgets.QLabel("READY")
        self.v_badge.setAlignment(QtCore.Qt.AlignCenter)
        self.v_badge.setMinimumHeight(86)
        self._badge("READY", "idle")
        vl.addWidget(self.v_badge)
        self.v_reason = QtWidgets.QLabel("Place a ball and press Inspect ball.")
        self.v_reason.setWordWrap(True)
        self.v_reason.setStyleSheet("font-size: 15px; font-weight: 600;")
        vl.addWidget(self.v_reason)
        row = QtWidgets.QHBoxLayout()
        self.v_thumb = QtWidgets.QLabel()
        self.v_thumb.setFixedSize(170, 170)
        self.v_thumb.setStyleSheet(f"background: {C['idle_bg']}; border-radius: 4px;")
        self.v_thumb.setAlignment(QtCore.Qt.AlignCenter)
        row.addWidget(self.v_thumb)
        self.v_info = QtWidgets.QLabel("—")
        self.v_info.setWordWrap(True)
        self.v_info.setAlignment(QtCore.Qt.AlignTop)
        self.v_info.setStyleSheet(f"color: {C['muted']};")
        row.addWidget(self.v_info, 1)
        vl.addLayout(row)
        right.addWidget(vf)

        bf, bl = panel("Batch")
        r1 = QtWidgets.QHBoxLayout()
        self.e_batch = QtWidgets.QLineEdit(self.batch_id)
        self.e_batch.setToolTip("Batch ID from the client's lot / job sheet")
        b_new = QtWidgets.QPushButton("Start new batch")
        b_new.clicked.connect(self._new_batch)
        r1.addWidget(QtWidgets.QLabel("Batch ID"))
        r1.addWidget(self.e_batch, 1)
        r1.addWidget(b_new)
        bl.addLayout(r1)
        grid = QtWidgets.QGridLayout()
        self.k = {}
        for i, (key, label) in enumerate((("inspected", "Inspected"), ("OK", "OK"), ("REWORK", "Rework"),
                                          ("pct", "Rework %"), ("cycle", "Last cycle"), ("rate", "Balls / min"))):
            box = QtWidgets.QVBoxLayout()
            h = QtWidgets.QLabel(label.upper())
            h.setObjectName("h")
            v = QtWidgets.QLabel("—")
            v.setObjectName("big")
            box.addWidget(h)
            box.addWidget(v)
            grid.addLayout(box, i // 3, i % 3)
            self.k[key] = v
        bl.addLayout(grid)
        self.rate_note = QtWidgets.QLabel(f"Full-machine target: {FULL_MACHINE_TARGET:.0f} balls/min "
                                          "(this PoC rig is a demonstrator)")
        self.rate_note.setStyleSheet(f"color: {C['muted']}; font-size: 11px;")
        bl.addWidget(self.rate_note)
        right.addWidget(bf)

        acts = QtWidgets.QHBoxLayout()
        self.b_go = QtWidgets.QPushButton("Inspect ball")
        self.b_go.setObjectName("primary")
        self.b_go.clicked.connect(self.start)
        self.b_stop = QtWidgets.QPushButton("Stop")
        self.b_stop.setObjectName("danger")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self.stop)
        self.b_export = QtWidgets.QPushButton("Export batch report")
        self.b_export.clicked.connect(self._export)
        acts.addWidget(self.b_go, 2)
        acts.addWidget(self.b_stop, 1)
        acts.addWidget(self.b_export, 1)
        right.addLayout(acts)
        self.status = QtWidgets.QLabel("Ready")
        self.status.setStyleSheet(f"color: {C['muted']};")
        right.addWidget(self.status)

        hf, hl = panel("Recent balls")
        self.t_recent = QtWidgets.QTableWidget(0, 5)
        self.t_recent.setHorizontalHeaderLabels(["Time", "Ball ID", "Verdict", "Reason", "Worst score / threshold"])
        self.t_recent.horizontalHeader().setStretchLastSection(True)
        self.t_recent.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        self.t_recent.setColumnWidth(0, 80)
        self.t_recent.setColumnWidth(1, 190)
        self.t_recent.setColumnWidth(2, 90)
        self.t_recent.verticalHeader().setVisible(False)
        self.t_recent.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.t_recent.setMaximumHeight(200)
        hl.addWidget(self.t_recent)
        root.addWidget(hf)
        return w

    def _engineering_tab(self):
        w = QtWidgets.QWidget()
        root = QtWidgets.QHBoxLayout(w)
        root.setContentsMargins(14, 12, 14, 12)
        left = QtWidgets.QVBoxLayout()
        root.addLayout(left, 2)

        cf, cl = panel("Camera")
        self.e_clarity = QtWidgets.QLabel("ball sharpness — · brightness —")
        cl.addWidget(self.e_clarity)
        self.e_locked = QtWidgets.QLabel("—")
        self.e_locked.setWordWrap(True)
        self.e_locked.setStyleSheet(f"color: {C['muted']};")
        cl.addWidget(self.e_locked)
        fr = QtWidgets.QHBoxLayout()
        self.s_focus = QtWidgets.QDoubleSpinBox()
        self.s_focus.setRange(0.0, 15.0)
        self.s_focus.setSingleStep(0.1)
        self.s_focus.setSuffix(" dpt")
        b_apply = QtWidgets.QPushButton("Set focus")
        b_apply.clicked.connect(lambda: self._run_task(lambda: self.cam.set_lens_position(self.s_focus.value()),
                                                       "Focus set"))
        fr.addWidget(QtWidgets.QLabel("Lens"))
        fr.addWidget(self.s_focus)
        fr.addWidget(b_apply)
        cl.addLayout(fr)
        for text, fn, msg in (("Focus sweep (on the ball)", lambda: self.cam.sweep_focus(), "Focus sweep done"),
                              ("Re-lock focus + exposure", lambda: self.cam.setup(log=lambda m: None), "Camera re-locked"),
                              ("Flicker test (ball still)", lambda: rig.flicker_test(self.cam, log=lambda m: None),
                               "Flicker test")):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, f=fn, m=msg: self._run_task(f, m))
            cl.addWidget(b)
        left.addWidget(cf)

        sf, sl = panel("Scan")
        self.c_mode = QtWidgets.QComboBox()
        self.c_mode.addItems(["Fast scan (about 6 s)", "Stop-and-shoot (slow, sharpest)"])
        self.c_step = QtWidgets.QComboBox()
        self.c_step.addItems(["20", "30", "45", "15", "10"])
        self.x_keep = QtWidgets.QCheckBox("Keep pictures of OK balls")
        self.x_video = QtWidgets.QCheckBox("Save spin video")
        sl.addWidget(self.c_mode)
        r = QtWidgets.QHBoxLayout()
        r.addWidget(QtWidgets.QLabel("Degrees between pictures"))
        r.addWidget(self.c_step)
        sl.addLayout(r)
        sl.addWidget(self.x_keep)
        sl.addWidget(self.x_video)
        b_open = QtWidgets.QPushButton("Open last run folder")
        b_open.clicked.connect(self._open_run)
        sl.addWidget(b_open)
        left.addWidget(sf)

        mf, ml = panel("Model")
        self.e_model = QtWidgets.QLabel("—")
        self.e_model.setWordWrap(True)
        self.e_model.setStyleSheet(f"color: {C['muted']};")
        ml.addWidget(self.e_model)
        left.addWidget(mf)
        left.addStretch(1)

        right = QtWidgets.QVBoxLayout()
        root.addLayout(right, 3)
        pf, pl = panel("Pictures of the last ball")
        self.t_pics = QtWidgets.QTableWidget(0, 7)
        self.t_pics.setHorizontalHeaderLabels(["#", "Axis", "Deg", "Status", "Score", "Score / thr", "Suspected"])
        self.t_pics.horizontalHeader().setStretchLastSection(True)
        self.t_pics.verticalHeader().setVisible(False)
        self.t_pics.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.t_pics.itemSelectionChanged.connect(self._show_picture)
        pl.addWidget(self.t_pics)
        self.e_pic = QtWidgets.QLabel()
        self.e_pic.setFixedHeight(230)
        self.e_pic.setAlignment(QtCore.Qt.AlignCenter)
        pl.addWidget(self.e_pic)
        right.addWidget(pf, 3)
        lf, lg = panel("System log")
        self.logbox = QtWidgets.QPlainTextEdit()
        self.logbox.setReadOnly(True)
        lg.addWidget(self.logbox)
        right.addWidget(lf, 2)
        self.live.clarity.connect(lambda s, b: self.e_clarity.setText(
            f"ball sharpness {s:.0f} · ball brightness {b:.0f} / 255"))
        self._results: list[FrameResult] = []
        return w

    # ------------------------------------------------------------------ state
    def log(self, msg: str):
        self.logbox.appendPlainText(f"{datetime.now():%H:%M:%S}  {msg}")

    def _badge(self, text, kind):
        self.v_badge.setText(text)
        self.v_badge.setStyleSheet(f"background: {C[kind + '_bg']}; color: {C[kind]}; font-size: 40px; "
                                   f"font-weight: 800; border-radius: 6px; letter-spacing: 2px;")

    def _load_model(self):
        try:
            self.insp = BallInspector(self.args.model)
            self.insp.set_expected_radius(self.cfg.get("ball_radius_frac"))
            m = self.insp.manifest
            td = m.get("training_data", {})
            self.e_model.setText(
                f"{m.get('name')} · trained {m.get('created_at', '')[:10]}\n"
                f"{td.get('good_images')} good images · {td.get('source_note') or 'source not recorded'}\n"
                f"threshold {self.insp.threshold:.2f} ({m.get('threshold_method', '')})")
            set_light(self.l_model, True, f"Model {m.get('name')}", self.e_model.text())
            self.log(f"model loaded: {self.args.model}")
        except Exception as e:                                         # noqa: BLE001
            self.insp = None
            set_light(self.l_model, False, "Model missing", str(e))
            self.log(f"MODEL NOT LOADED: {e}")
            self.b_go.setEnabled(False)

    def _refresh_lights(self):
        set_light(self.l_cam, self.cam is not None, "Camera", getattr(self.cam, "name", ""))
        set_light(self.l_rotor, self.rotor is not None, "Rotor" if self.rotor else "Rotor not connected",
                  getattr(self.rotor, "banner", ""))
        live = dict(self.cfg)
        live["locked"] = getattr(self.cam, "locked", {})
        trained = (self.insp.manifest.get("training_data", {}).get("camera_settings") if self.insp else None)
        ok, msg = settings_match(live, trained)
        set_light(self.l_settings, ok, "Camera settings " + ("match model" if ok else
                                                             "differ from model" if ok is False else "not checked"), msg)
        lk = live["locked"]
        self.e_locked.setText(f"exposure {lk.get('ExposureTime', '—')} µs · gain {lk.get('AnalogueGain', '—')} · "
                              f"lens {lk.get('LensPosition', '—')} dpt\nframing: crop {self.cfg.get('crop')}, "
                              f"centre ({self.cfg.get('cx')}, {self.cfg.get('cy')}), "
                              f"calibrated {self.cfg.get('calibrated_at') or 'NO - run --calibrate'}\n{msg}")

    def _new_batch(self):
        self.batch_id = self.e_batch.text().strip() or datetime.now().strftime("B%Y%m%d-%H%M")
        self.e_batch.setText(self.batch_id)
        self.ball_no = 0
        self.counts = {"inspected": 0, "OK": 0, "REWORK": 0}
        self.cycle_times.clear()
        self.t_recent.setRowCount(0)
        self._update_counts()
        self._badge("READY", "idle")
        self.v_reason.setText(f"Batch {self.batch_id} started.")
        self.log(f"new batch {self.batch_id}")

    def _update_counts(self):
        n = self.counts["inspected"]
        self.k["inspected"].setText(str(n))
        self.k["OK"].setText(str(self.counts["OK"]))
        self.k["REWORK"].setText(str(self.counts["REWORK"]))
        self.k["pct"].setText(f"{100 * self.counts['REWORK'] / n:.0f} %" if n else "—")
        if self.cycle_times:
            self.k["cycle"].setText(f"{self.cycle_times[-1][1]:.1f} s")
            recent = [c for _, c in self.cycle_times[-10:]]
            self.k["rate"].setText(f"{60 / np.mean(recent):.1f}")

    # ------------------------------------------------------------------ actions
    def _run_task(self, fn, msg):
        if self.task and self.task.isRunning():
            return
        self.task = Task(fn)
        self.task.done.connect(lambda r: (self.log(f"{msg}: {r}"), self._refresh_lights()))
        self.task.failed.connect(lambda e: self.log(f"{msg} FAILED: {e}"))
        self.task.start()

    def start(self):
        if self.insp is None or (self.worker and self.worker.isRunning()):
            return
        if self.e_batch.text().strip() != self.batch_id:
            self._new_batch()
        self.ball_no += 1
        ball_id = f"{self.batch_id}-{self.ball_no:04d}"
        opts = {"out": getattr(self.args, "out", str(ROOT / "runs")), "step": float(self.c_step.currentText()),
                "stop_mode": self.c_mode.currentIndex() == 1, "speed": getattr(self.args, "speed", None),
                "keep_pictures": self.x_keep.isChecked(), "save_video": self.x_video.isChecked(),
                "ball_id": ball_id, "batch_id": self.batch_id}
        self._results = []
        self.t_pics.setRowCount(0)
        self._badge("INSPECTING", "warn")
        self.v_reason.setText(f"Ball {ball_id}")
        self.v_thumb.clear()
        self.b_go.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.worker = InspectWorker(self.cam, self.rotor, self.insp, opts)
        self.worker.status.connect(self.status.setText)
        self.worker.log.connect(self.log)
        self.worker.picture.connect(self._on_picture)
        self.worker.finished_ball.connect(lambda v, b=ball_id: self._on_ball(v, b))
        self.worker.failed.connect(self._on_failed)
        self.worker.start()
        self.log(f"inspecting {ball_id}")

    def stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.abort()
            self.status.setText("Stopping...")

    def _on_picture(self, r: FrameResult):
        self._results.append(r)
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
        self.b_go.setEnabled(True)
        self.b_stop.setEnabled(False)
        ok = v["verdict"] == "OK"
        self._badge(v["verdict"], "ok" if ok else "bad")
        self.v_reason.setText(f"{ball_id}: " + (v["reason"] or "no defect found").upper()
                              if not ok else f"{ball_id}: no defect found" + (f" ({v['reason']})" if v["reason"] else ""))
        if v.get("worst_overlay") is not None:
            self.v_thumb.setPixmap(to_pixmap(cv2.resize(v["worst_overlay"], (170, 170))))
        wm = v.get("worst_meta", {})
        ratio = v.get("worst_ratio")
        self.v_info.setText(
            f"Worst picture: {wm.get('axis', '—')} {wm.get('ball_deg', 0):.0f}°\n"
            f"Score / threshold: {ratio if ratio is not None else '—'}\n"
            f"Pictures over threshold: {v['pictures_over_threshold']} of {v['pictures']}\n"
            f"Capture {v['capture_s']:.1f} s + check {v['processing_s']:.1f} s = {v['total_s']:.1f} s\n"
            f"{datetime.now():%Y-%m-%d %H:%M:%S}")
        self.counts["inspected"] += 1
        self.counts["OK" if ok else "REWORK"] += 1
        self.cycle_times.append((time.time(), v["total_s"]))
        self._update_counts()
        self.t_recent.insertRow(0)
        for j, val in enumerate([f"{datetime.now():%H:%M:%S}", ball_id, v["verdict"], v["reason"],
                                 "—" if ratio is None else f"{ratio:.2f}"]):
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
        self.status.setText(f"Done. Saved to {v['run_dir']}")
        self.last_run = v["run_dir"]
        self.log(f"{ball_id}: {v['verdict']} {v['reason']} ({v['total_s']:.1f} s)")

    def _on_failed(self, err: str):
        self.b_go.setEnabled(True)
        self.b_stop.setEnabled(False)
        self._badge("ERROR", "bad")
        self.v_reason.setText(f"Inspection failed: {err}. Treat this ball as REWORK.")
        self.log(f"ERROR: {err}")

    def _batch_csv(self) -> Path:
        p = ROOT / "reports" / "batches" / f"{self.batch_id}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _record(self, v: dict, ball_id: str):
        """Traceability: one row per ball, appended to reports/batches/<batch>.csv."""
        lk = v.get("camera_settings", {}).get("locked", {})
        row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "batch_id": self.batch_id,
               "ball_id": ball_id, "verdict": v["verdict"], "reason": v["reason"],
               "worst_score_over_threshold": v.get("worst_ratio"), "threshold": round(v["threshold"], 3),
               "pictures": v["pictures"], "pictures_over_threshold": v["pictures_over_threshold"],
               "pictures_without_ball": v["pictures_without_ball"], "capture_s": v["capture_s"],
               "processing_s": v["processing_s"], "total_s": v["total_s"],
               "model": self.insp.manifest.get("name"), "model_sha256": self.insp.manifest.get("stats_sha256", "")[:12],
               "exposure_us": lk.get("ExposureTime"), "gain": lk.get("AnalogueGain"),
               "lens_dpt": lk.get("LensPosition"), "run_dir": v["run_dir"]}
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
        d = getattr(self, "last_run", None)
        if d:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    def closeEvent(self, e):
        if self.worker and self.worker.isRunning():
            self.worker.abort()
            self.worker.wait(3000)
        self.live.timer.stop()
        super().closeEvent(e)


def launch(cam, args, cfg) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rotor = None
    if not getattr(args, "no_rotor", False):
        try:
            rotor = rig.Rotor(args.port or rig.find_port())
        except Exception as e:                                         # noqa: BLE001
            print(f"[WARN] rotor not connected: {e}")
    threading.Thread(target=lambda: cam.setup(log=print), daemon=True).start()
    win = Dashboard(cam, rotor, args, cfg)
    QtCore.QTimer.singleShot(4000, win._refresh_lights)
    win.show()
    try:
        return app.exec_()
    finally:
        if rotor:
            rotor.close()
