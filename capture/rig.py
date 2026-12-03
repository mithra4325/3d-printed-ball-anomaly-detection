"""Rig hardware: Arduino UNO rotor (MUP_Rotor firmware v4) and the Pi camera.

Used by poc_spin_live.py (command line) and dashboard/inspection_gui.py.

Changes from v4
- Framing comes from config/camera.json (written by `poc_spin_live.py --calibrate`), so the ball is
  centred and the same size in every session.
- Focus and exposure are measured ON THE BALL (found in the picture), not on the whole frame,
  so dark brackets or bright rollers no longer drive them.
- Exposure is adjusted until the ball's brightness reaches the target, then everything is locked
  (exposure, gain, white balance, lens position) and recorded.
- flicker_test() measures brightness stability of a still ball (LED / mains flicker check).
"""
from __future__ import annotations

import csv
import glob
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_MODEL_ROOT = Path(__file__).resolve().parents[1] / "model"
if str(_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(_MODEL_ROOT))

from thangaball import ballprep
from thangaball.config import save_camera_config

try:
    import serial
except ImportError:          # the dashboard can still open for offline review
    serial = None

BANNER = "MUP rotor"
CLOCK = time.CLOCK_MONOTONIC          # replaced by the camera's clock when it differs


def now_ns() -> int:
    return time.clock_gettime_ns(CLOCK)


# ============================================================================= UNO
def find_port() -> str:
    ports = sorted(glob.glob("/dev/ttyACM*")) + sorted(glob.glob("/dev/ttyUSB*"))
    if not ports:
        raise RuntimeError("No Arduino on /dev/ttyACM* or /dev/ttyUSB*. Is the UNO plugged into the Pi?")
    return ports[0]


class Rotor:
    """Serial link to MUP_Rotor.ino. Protocol unchanged from v4 (S, V, Q, G, W1, K, !, H)."""

    def __init__(self, port: str):
        if serial is None:
            raise RuntimeError("pyserial missing: sudo apt install python3-serial")
        self.port = port
        try:
            self.s = serial.Serial(port, 115200, timeout=0.05)
        except serial.SerialException as e:
            raise RuntimeError(f"Cannot open {port}: {e}. Close the Arduino Serial Monitor.") from e
        self.banner = ""
        for attempt, wait in ((None, 4.0), ("H", 2.0), ("H", 2.0)):
            if attempt:
                self.s.reset_input_buffer()
                self.send(attempt)
            t0 = time.time()
            while time.time() - t0 < wait:
                line = self.readline(0.5)
                if line and BANNER in line:
                    self.banner = line
                    self._drain(0.6)
                    return
        raise RuntimeError(f"The board on {port} did not answer as the MUP rotor. "
                           "Is MUP_Rotor.ino uploaded, and is the Serial Monitor closed?")

    def _drain(self, secs):
        t0 = time.time()
        while time.time() - t0 < secs:
            self.readline(0.2)

    def readline(self, timeout):
        t0 = time.time()
        buf = b""
        while time.time() - t0 < timeout:
            buf += self.s.readline()
            if buf.endswith(b"\n"):
                break
        return buf.decode(errors="replace").strip() or None

    def send(self, cmd):
        self.s.write((cmd + "\n").encode())

    def ask(self, cmd, timeout=3.0):
        self.send(cmd)
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = self.readline(timeout)
            if line:
                return line
        return None

    def close(self):
        self.s.close()


# ============================================================================= images
def _sobel_x(a: np.ndarray) -> np.ndarray:
    """3x3 horizontal Sobel gradient (immune to horizontal rolling-shutter flicker bands)."""
    g = a.astype(np.float32).mean(axis=2)
    dx = g[:, 2:] - g[:, :-2]
    return dx[:-2, :] + 2.0 * dx[1:-1, :] + dx[2:, :]


def sharpness(a: np.ndarray) -> float:
    """Horizontal focus contrast inside the array (immune to horizontal rolling-shutter flicker bands)."""
    return float(_sobel_x(a).var())


def ball_disc_sharpness(a: np.ndarray, radius_frac: float | None = None) -> float:
    """Sharpness strictly inside the inner 65% circular disc of the centred ball (excludes rim & background)."""
    h, w = a.shape[:2]
    r = (radius_frac or 0.35) * w * 0.65
    yy, xx = np.ogrid[:h, :w]
    m = ((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2) <= r ** 2
    sx = _sobel_x(a)
    vals = sx[m[1:-1, 1:-1]]
    return float(vals.var()) if vals.size else float(sx.var())


def ball_roi(a: np.ndarray, radius_frac: float | None = None):
    """(patch, Ball) of the ball area: found in the picture; falls back to a centred disc."""
    h, w = a.shape[:2]
    r_range = None
    if radius_frac:
        r_range = (radius_frac * 0.7 * w / min(h, w), radius_frac * 1.3 * w / min(h, w))
    b = ballprep.find_ball(a, r_range=r_range)
    if b is None:
        r = (radius_frac or 0.25) * w
        b = ballprep.Ball(w / 2, h / 2, r)
    rr = int(b.r * 0.75)
    x0, y0 = max(0, int(b.x) - rr), max(0, int(b.y) - rr)
    return a[y0:int(b.y) + rr, x0:int(b.x) + rr], b


def similarity(a, b):
    x = np.asarray(Image.fromarray(a).convert("L").resize((96, 96)), dtype=np.float32).ravel()
    y = np.asarray(Image.fromarray(b).convert("L").resize((96, 96)), dtype=np.float32).ravel()
    x -= x.mean()
    y -= y.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / d) if d else 0.0


def contact_sheet(rows, path, tile=160):
    rows = [r for r in rows if r]
    if not rows:
        return
    cols = max(len(r) for r in rows)
    sheet = Image.new("RGB", (cols * tile, len(rows) * tile), (20, 20, 20))
    for ri, r in enumerate(rows):
        for ci, p in enumerate(r):
            sheet.paste(Image.open(p).resize((tile, tile)), (ci * tile, ri * tile))
    sheet.save(path, quality=90)


def save_video(frames, path, fps) -> bool:
    if not frames or not shutil.which("ffmpeg"):
        return False
    h, w = frames[0][1].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w}x{h}", "-r", f"{fps:.2f}", "-i", "-", "-c:v", "libx264",
                          "-preset", "veryfast", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for _, a in frames:
        p.stdin.write(np.ascontiguousarray(a).tobytes())
    p.stdin.close()
    p.wait()
    return os.path.isfile(path) and os.path.getsize(path) > 0


# ============================================================================= cameras
class StreamCamera:
    """A thread keeps (time_ns, rgb array) of every frame while recording."""

    def __init__(self):
        self.frames = []
        self.recording = False
        self.running = False
        self.last = None
        self.last_lens_pos = None
        self.last_af_state = None
        self.last_md: dict = {}
        self.cond = threading.Condition()
        self.fps = 0.0
        self.name = ""
        self.out_size = (0, 0)
        self.radius_frac = None

    def _push(self, t_ns, arr, lens_pos: float | None = None, af_state: int | None = None,
              md: dict | None = None):
        with self.cond:
            self.last = (t_ns, arr)
            self.last_lens_pos = lens_pos
            if af_state is not None:
                self.last_af_state = int(af_state)
            if md is not None:
                self.last_md = md
            if self.recording:
                self.frames.append((t_ns, arr))
            self.cond.notify_all()

    @staticmethod
    def _aborted(should_abort) -> bool:
        return bool(should_abort and should_abort())

    def _wait_until(self, t_end: float, should_abort=None) -> bool:
        """Sleep until monotonic time t_end in short slices; return False if aborted."""
        while time.monotonic() < t_end:
            if self._aborted(should_abort):
                return False
            time.sleep(min(0.05, max(0.005, t_end - time.monotonic())))
        return not self._aborted(should_abort)

    def start_recording(self):
        with self.cond:
            self.frames = []
            self.recording = True

    def stop_recording(self):
        with self.cond:
            self.recording = False
            return list(self.frames)

    def frame_after(self, t_ns, timeout=2.0, should_abort=None):
        end = time.monotonic() + timeout
        with self.cond:
            while time.monotonic() < end:
                if self._aborted(should_abort):
                    return None
                if self.last is not None and self.last[0] > t_ns:
                    return self.last
                self.cond.wait(min(0.05, max(0.005, end - time.monotonic())))
        return None if self._aborted(should_abort) else self.last

    def frame_after_meta(self, t_ns, timeout=2.0, should_abort=None):
        end = time.monotonic() + timeout
        with self.cond:
            while time.monotonic() < end:
                if self._aborted(should_abort):
                    return None
                if self.last is not None and self.last[0] > t_ns:
                    return self.last[0], self.last[1], self.last_lens_pos
                self.cond.wait(min(0.05, max(0.005, end - time.monotonic())))
        if self._aborted(should_abort):
            return None
        return None if self.last is None else (self.last[0], self.last[1], self.last_lens_pos)

    def settings(self) -> dict:
        return {"camera": self.name}

    def recalibrate_frame(self, timeout_s: float = 5.0, should_abort=None) -> dict:
        """Adjust framing and lighting/focus for the current frame (no-op on base camera)."""
        return self.settings()


class PiCamera(StreamCamera):
    """Arducam Module 3 (IMX708) through Picamera2: square sensor crop around the ball,
    focus / exposure measured on the ball and locked, sensor timestamps."""

    def __init__(self, cfg: dict, camera_index: int = 0, crop_override: float | None = None):
        super().__init__()
        from libcamera import controls
        from picamera2 import Picamera2
        global CLOCK
        self.controls = controls
        self.cfg = dict(cfg)
        self.cam = Picamera2(camera_index)
        props = self.cam.camera_properties
        if "PixelArraySize" in props:
            full_w, full_h = props["PixelArraySize"]
        else:
            full_w, full_h = max(m["size"] for m in self.cam.sensor_modes)
        self.full = (full_w, full_h)

        modes = sorted(self.cam.sensor_modes, key=lambda m: m["size"][0] * m["size"][1])
        mode = modes[-1] if cfg.get("mode", "full") == "full" else next(
            (m for m in modes if m.get("fps", 0) >= 50 and m["size"][0] >= 1500), modes[-1])
        self.fps = float(mode.get("fps", 14))
        crop = crop_override if crop_override is not None else float(cfg["crop"])
        side = int(full_h * min(1.0, crop)) // 2 * 2
        x = min(max(0, int(float(cfg["cx"]) * full_w - side / 2)), full_w - side)
        y = min(max(0, int(float(cfg["cy"]) * full_h - side / 2)), full_h - side)
        scale = mode["size"][1] / full_h
        out = int(min(side * scale, int(cfg.get("max_size", 800)))) // 16 * 16
        self.out_size = (out, out)
        self.crop_box = (x, y, side, side)
        conf = self.cam.create_video_configuration(
            main={"size": (out, out), "format": "RGB888"},
            sensor={"output_size": mode["size"], "bit_depth": mode.get("bit_depth", 10)},
            buffer_count=6,
            controls={"FrameRate": self.fps, "ScalerCrop": (x, y, side, side)})
        self.cam.configure(conf)
        self.cam.start()
        time.sleep(0.8)
        ts = self.cam.capture_metadata()["SensorTimestamp"]
        for clk in (time.CLOCK_MONOTONIC, getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC)):
            if 0 <= time.clock_gettime_ns(clk) - ts < 2_000_000_000:
                CLOCK = clk
                break
        self.name = (f"Pi camera, sensor {mode['size'][0]}x{mode['size'][1]} @ {self.fps:.0f} fps, "
                     f"crop {side}x{side} at ({x},{y}) -> {out}x{out} px")
        self.radius_frac = cfg.get("ball_radius_frac") if crop_override is None else None
        self.locked: dict = {}
        self.lens_pos = None

    # ------------------------------------------------------------------ helpers
    def _ensure_loop(self):
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _fresh(self, settle=0.15, timeout=1.5, should_abort=None):
        if settle > 0 and not self._wait_until(time.monotonic() + settle, should_abort):
            return None
        f = self.frame_after(now_ns(), timeout=timeout, should_abort=should_abort)
        return None if f is None else f[1]

    def set_lens_position(self, dioptre):
        c = self.controls
        dioptre = float(max(0.0, min(15.0, dioptre)))
        self.cam.set_controls({"AfMode": c.AfModeEnum.Manual, "LensPosition": dioptre})
        self.lens_pos = dioptre
        self.locked["LensPosition"] = round(dioptre, 3)
        return dioptre

    def _settle_frames(self, target_lp: float, count: int = 3, settle_s: float = 0.22,
                       deadline: float | None = None, should_abort=None):
        """Move lens to target_lp and return `count` frames captured AFTER VCM + pipeline settle."""
        self.set_lens_position(target_lp)
        t_last = now_ns()
        end_t = time.monotonic() + 1.6
        if deadline is not None:
            end_t = min(end_t, deadline)
        min_ready_t = time.monotonic() + settle_s
        discarded = 0
        settled_seen = False
        while time.monotonic() < end_t:
            if self._aborted(should_abort):
                return []
            rem = max(0.05, end_t - time.monotonic())
            f = self.frame_after_meta(t_last, timeout=min(0.5, rem), should_abort=should_abort)
            if f is None or f[0] <= t_last:
                break
            t_last, _arr, lp = f
            discarded += 1
            if time.monotonic() < min_ready_t:
                continue
            if lp is not None:
                if abs(lp - target_lp) <= 0.12:
                    if settled_seen:
                        break
                    settled_seen = True
            elif discarded >= 6:
                break

        out = []
        for _ in range(count):
            if self._aborted(should_abort) or (deadline is not None and time.monotonic() >= deadline):
                break
            rem = 0.6 if deadline is None else max(0.05, min(0.6, deadline - time.monotonic()))
            f = self.frame_after_meta(t_last, timeout=rem, should_abort=should_abort)
            if f is None or f[0] <= t_last:
                break
            t_last = f[0]
            out.append(f[1])
        return out

    def sweep_focus(self, deadline: float | None = None, should_abort=None):
        """Settled contrast focus sweep around PDAF (or full macro bench range if PDAF failed)."""
        self._ensure_loop()
        pdaf_ok = self.lens_pos is not None and 4.0 <= self.lens_pos <= 14.5
        center = round(float(self.lens_pos), 2) if pdaf_ok else 9.5
        measured: dict[float, float] = {}

        def stopped() -> bool:
            return self._aborted(should_abort) or (deadline is not None and time.monotonic() >= deadline)

        def measure(pos: float) -> float:
            if stopped():
                return -1.0
            p = round(float(max(4.0, min(15.0, pos))), 2)
            for prev_p, prev_s in measured.items():
                if abs(prev_p - p) < 0.08:
                    return prev_s
            frames = self._settle_frames(p, count=3, settle_s=0.20, deadline=deadline, should_abort=should_abort)
            vals = [ball_disc_sharpness(a, self.radius_frac) for a in frames]
            s = float(np.median(vals)) if vals else -1.0
            measured[p] = s
            return s

        best_pos = center
        best = measure(center)

        if pdaf_ok:
            lo, hi, step = max(4.0, center - 1.5), min(15.0, center + 1.5), 0.5
        else:
            lo, hi, step = 5.0, 14.0, 1.0

        for pos in np.arange(lo, hi + 1e-6, step):
            if stopped():
                break
            p = round(float(pos), 2)
            s = measure(p)
            if s > best:
                best, best_pos = s, p

        fine_step = 0.2 if pdaf_ok else 0.25
        for pos in np.arange(max(4.0, best_pos - 0.5), min(15.0, best_pos + 0.5) + 1e-6, fine_step):
            if stopped():
                break
            p = round(float(pos), 2)
            s = measure(p)
            if s > best:
                best, best_pos = s, p

        if not self._aborted(should_abort):
            if deadline is not None and time.monotonic() >= deadline:
                self.set_lens_position(best_pos)
            else:
                self._settle_frames(best_pos, count=1, settle_s=0.20, deadline=deadline, should_abort=should_abort)
        return best_pos, best

    def _run_pdaf(self, x: int, y: int, side: int, af_timeout: float = 2.6,
                  deadline: float | None = None, should_abort=None) -> bool:
        """Run IMX708 PDAF without blocking picamera2's job queue; abortable and bounded."""
        c = self.controls
        scanning_v = int(c.AfStateEnum.Scanning.value)
        focused_v = int(c.AfStateEnum.Focused.value)
        failed_v = int(c.AfStateEnum.Failed.value)
        idle_v = int(c.AfStateEnum.Idle.value)

        af = {"AfMode": c.AfModeEnum.Auto, "AfTrigger": c.AfTriggerEnum.Start}
        if hasattr(c, "AfRangeEnum"):
            af["AfRange"] = c.AfRangeEnum.Full
        if hasattr(c, "AfMeteringEnum"):
            af["AfMetering"] = c.AfMeteringEnum.Windows
            af["AfWindows"] = [(int(x + side * 0.3), int(y + side * 0.3), int(side * 0.4), int(side * 0.4))]
        self.cam.set_controls(af)

        t_start = time.monotonic()
        end_t = t_start + af_timeout
        if deadline is not None:
            end_t = min(end_t, deadline)
        t_ns0 = now_ns()
        saw_scanning = False
        af_ok = False
        while time.monotonic() < end_t:
            if self._aborted(should_abort):
                break
            with self.cond:
                t_cur = self.last[0] if self.last is not None else 0
                st = self.last_af_state
                lp = self.last_lens_pos
            if t_cur > t_ns0 and st is not None:
                if st == scanning_v:
                    saw_scanning = True
                elif saw_scanning and st in (focused_v, failed_v, idle_v):
                    if st == focused_v and lp is not None:
                        self.set_lens_position(lp)
                        af_ok = True
                    break
            if not saw_scanning and time.monotonic() - t_start > 1.25:
                break
            time.sleep(0.04)

        if not af_ok:
            cancel = {"AfMode": c.AfModeEnum.Manual}
            if hasattr(c, "AfTriggerEnum") and hasattr(c.AfTriggerEnum, "Cancel"):
                cancel["AfTrigger"] = c.AfTriggerEnum.Cancel
            if self.lens_pos is not None:
                cancel["LensPosition"] = float(self.lens_pos)
            try:
                self.cam.set_controls(cancel)
            except Exception:                                          # noqa: BLE001
                pass
        return af_ok

    def setup(self, sweep: bool = False, log=print, deadline: float | None = None, should_abort=None):
        """Autofocus (IMX708 PDAF) -> lock exposure on the ball -> fallback sweep if needed -> lock all."""
        c = self.controls
        target = float(self.cfg.get("target_brightness", 125))
        max_exp = int(self.cfg.get("max_exposure_us", 2500))
        self.cam.set_controls({"AeEnable": True, "AwbEnable": True})
        self._ensure_loop()
        warmup = 0.25 if deadline is not None else 0.8
        self._wait_until(min(deadline, time.monotonic() + warmup) if deadline else (time.monotonic() + warmup),
                         should_abort)

        def timed_out() -> bool:
            return self._aborted(should_abort) or (deadline is not None and time.monotonic() >= deadline)

        # 1. autofocus (bounded + abortable, window on centre where the ball is after calibration)
        x, y, side, _ = self.crop_box
        af_ok = False
        if not timed_out():
            try:
                af_budget = 2.6 if deadline is None else max(0.0, (deadline - time.monotonic()) - 0.85)
                if af_budget >= 0.4:
                    af_ok = self._run_pdaf(x, y, side, af_timeout=af_budget,
                                           deadline=deadline, should_abort=should_abort)
            except Exception as e:                                    # noqa: BLE001
                log(f"autofocus skipped: {e}")

        md = dict(self.last_md) if self.last_md else {}
        if not md:
            try:
                md = self.cam.capture_metadata()
            except Exception:                                          # noqa: BLE001
                md = {}
        if af_ok and self.lens_pos is not None:
            log(f"focus locked at {self.lens_pos:.2f} dioptre (PDAF)")
        elif not af_ok and deadline is None:
            self.lens_pos = None

        # 2. exposure: start from AE, cap to max_exposure, then scale until the BALL hits the target
        exp = float(md.get("ExposureTime", self.locked.get("ExposureTime", 1500)))
        gain = float(md.get("AnalogueGain", self.locked.get("AnalogueGain", 1.5)))
        colour = md.get("ColourGains") or self.locked.get("ColourGains")
        light = exp * gain                                            # exposure x gain = brightness
        exp = min(exp, max_exp)
        gain = min(16.0, max(1.0, light / max(exp, 1.0)))
        lock = {"AeEnable": False, "AwbEnable": False}
        if colour:
            lock["ColourGains"] = tuple(colour)

        settle_exp = 0.22 if deadline is not None else 0.35
        try:
            for _ in range(4):
                self.cam.set_controls({**lock, "ExposureTime": int(exp), "AnalogueGain": float(gain)})
                if timed_out():
                    break
                rem = 1.5 if deadline is None else max(0.05, deadline - time.monotonic())
                a = self._fresh(min(settle_exp, rem), timeout=min(0.8, rem), should_abort=should_abort)
                if a is None or timed_out():
                    break
                b = float(ball_roi(a, self.radius_frac)[0].mean())
                if abs(b - target) < 6 or b < 1:
                    break
                light = exp * gain * target / max(b, 1.0)
                exp = max(50.0, min(max_exp, light))                  # prefer exposure, then gain
                gain = float(min(16.0, max(1.0, light / exp)))
        finally:
            try:
                self.cam.set_controls({**lock, "ExposureTime": int(exp), "AnalogueGain": float(gain),
                                       "AfMode": c.AfModeEnum.Manual})
            except Exception:                                          # noqa: BLE001
                pass
        self.locked.update({"ExposureTime": int(exp), "AnalogueGain": round(gain, 3),
                            "ColourGains": [round(float(v), 4) for v in colour] if colour else None})

        # 3. contrast focus sweep only when explicitly requested or when PDAF did not lock AND budget allows
        if (sweep or not af_ok or self.lens_pos is None) and not self._aborted(should_abort):
            if deadline is None or (deadline - time.monotonic()) >= 1.2:
                pos, s = self.sweep_focus(deadline=deadline, should_abort=should_abort)
                log(f"focus locked at {pos:.2f} dioptre (sweep sharpness {s:.1f})")

        if not timed_out():
            rem = 1.5 if deadline is None else max(0.05, min(0.5, deadline - time.monotonic()))
            a = self._fresh(min(0.20, rem), timeout=rem, should_abort=should_abort)
            ball_b = float(ball_roi(a, self.radius_frac)[0].mean()) if a is not None else float("nan")
            log(f"exposure {exp / 1000:.2f} ms, gain {gain:.2f}, ball brightness {ball_b:.0f} (target {target:.0f}) - locked")
            if gain >= 8:
                log("WARNING: gain >= 8 adds noise that the model reads as anomaly. Add light (DC LED supply).")
        return self.settings()

    def settings(self) -> dict:
        return {"camera": self.name, "crop": self.cfg.get("crop"), "cx": self.cfg.get("cx"),
                "cy": self.cfg.get("cy"), "mode": self.cfg.get("mode"), "out_size": list(self.out_size),
                "locked": dict(self.locked)}

    def recalibrate_frame(self, timeout_s: float = 5.0, should_abort=None) -> dict:
        """Re-center sensor ScalerCrop on the ball and re-run focus + exposure lock within timeout_s."""
        self._ensure_loop()
        deadline = time.monotonic() + max(0.5, float(timeout_s))
        a = self._fresh(0.10, timeout=min(0.6, max(0.1, deadline - time.monotonic())), should_abort=should_abort)
        if self._aborted(should_abort) or time.monotonic() >= deadline:
            return self.settings()
        r_rng = None
        if self.radius_frac:
            r_rng = (self.radius_frac * 0.65, self.radius_frac * 1.35)
        b = ballprep.find_ball(a, r_range=r_rng, thorough=True) if a is not None else None
        full_w, full_h = self.full
        if b is None and not self._aborted(should_abort) and (deadline - time.monotonic()) >= 2.2:
            w_side = int(full_h * 0.50) // 2 * 2
            wx = (full_w - w_side) // 2
            wy = (full_h - w_side) // 2
            self.crop_box = (wx, wy, w_side, w_side)
            self.cam.set_controls({"ScalerCrop": self.crop_box})
            a = self._fresh(0.18, timeout=min(0.6, max(0.1, deadline - time.monotonic())),
                            should_abort=should_abort)
            if a is not None and not self._aborted(should_abort):
                b = ballprep.find_ball(a, r_range=(0.09, 0.26), thorough=True)
        if b is not None and a is not None and not self._aborted(should_abort) and time.monotonic() < deadline:
            x0, y0, side, _ = self.crop_box
            k = side / a.shape[1]
            sx, sy, sr = x0 + b.x * k, y0 + b.y * k, b.r * k
            fill = float(self.cfg.get("ball_fill", 0.75))
            new_side = max(64, min(full_h, int(2.0 * sr / fill) // 2 * 2))
            nx = min(max(0, int(sx - new_side / 2.0)), full_w - new_side)
            ny = min(max(0, int(sy - new_side / 2.0)), full_h - new_side)
            new_box = (nx, ny, new_side, new_side)
            changed = any(abs(new_box[i] - self.crop_box[i]) > 4 for i in range(4))
            self.crop_box = new_box
            self.cfg.update(
                crop=round(float(new_side / full_h), 4),
                cx=round(float(sx / full_w), 4),
                cy=round(float(sy / full_h), 4),
            )
            if changed:
                self.cam.set_controls({"ScalerCrop": self.crop_box})
                if time.monotonic() < deadline - 0.15:
                    self._fresh(0.12, timeout=min(0.4, max(0.1, deadline - time.monotonic())),
                                should_abort=should_abort)
        if self._aborted(should_abort) or time.monotonic() >= deadline - 0.25:
            return self.settings()
        return self.setup(sweep=False, log=lambda _m: None, deadline=deadline, should_abort=should_abort)

    def _loop(self):
        while self.running:
            req = self.cam.capture_request()
            try:
                md = req.get_metadata()
                arr = req.make_array("main")[:, :, ::-1].copy()       # BGR -> RGB
                lp = md.get("LensPosition")
            finally:
                req.release()
            self._push(md["SensorTimestamp"] + md.get("ExposureTime", 0) * 500, arr,
                       None if lp is None else float(lp), af_state=md.get("AfState"), md=md)

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self.running = False
        th = getattr(self, "thread", None)
        if th is not None and th.is_alive():
            th.join(timeout=1.5)
        try:
            self.cam.stop()
        except Exception:                                              # noqa: BLE001
            pass
        try:
            self.cam.close()
        except Exception:                                              # noqa: BLE001
            pass


class SimCamera(StreamCamera):
    """Stand-in camera for tests and offline demos: replays pictures from a folder (or grey frames)."""

    def __init__(self, folder: str | None = None, fps: float = 14.0, size: int = 512):
        super().__init__()
        self.fps = fps
        self.images = []
        if folder:
            for p in sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png"))):
                if not os.path.basename(p).startswith("sheet"):
                    self.images.append(np.asarray(Image.open(p).convert("RGB")))
        self.out_size = self.images[0].shape[1::-1] if self.images else (size, size)
        self.name = f"simulated camera ({len(self.images)} pictures) @ {fps:.0f} fps"
        self.locked = {"ExposureTime": 0, "AnalogueGain": 0, "LensPosition": 0}

    def setup(self, sweep=True, log=print, deadline=None, should_abort=None):
        if not self.running:
            self.running = True
            threading.Thread(target=self._loop, daemon=True).start()
        return self.settings()

    def sweep_focus(self):
        return 0.0, 0.0

    def set_lens_position(self, d):
        return d

    def _loop(self):
        n = 0
        while self.running:
            arr = self.images[n % len(self.images)] if self.images else np.full((*self.out_size[::-1], 3), 128, np.uint8)
            self._push(now_ns(), arr)
            n += 1
            time.sleep(1 / self.fps)

    def settings(self):
        return {"camera": self.name, "locked": self.locked}

    def close(self):
        self.running = False


# ============================================================================= checks
def flicker_test(cam: StreamCamera, n: int = 100, log=print, should_abort=None) -> dict:
    """Still ball, locked settings: brightness of the ball over n frames."""
    vals = []
    t_last = 0
    while len(vals) < n:
        if should_abort and should_abort():
            break
        f = cam.frame_after(t_last, timeout=2.0, should_abort=should_abort)
        if f is None:
            break
        t_last = f[0]
        vals.append(float(ball_roi(f[1], cam.radius_frac)[0].mean()))
    if not vals:
        return {"frames": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "verdict": "ABORTED"}
    v = np.array(vals)
    res = {"frames": len(v), "mean": round(float(v.mean()), 2), "std": round(float(v.std()), 2),
           "min": round(float(v.min()), 2), "max": round(float(v.max()), 2)}
    res["verdict"] = "FLICKER" if (res["std"] > 2 or res["max"] - res["min"] > 8) else "STABLE"
    log(f"flicker test: {res}")
    if res["verdict"] == "FLICKER":
        log("Brightness is not stable. Likely LED PWM dimming or mains ripple on the LED supply. "
            "Use a constant-current DC LED supply; software cannot fix this.")
    return res


# ============================================================================= scans
def write_frames_csv(out, rows, settings):
    locked = settings.get("locked", {}) if settings else {}
    with open(os.path.join(out, "frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "axis", "ball_deg", "file", "frame_offset_ms", "angle_error_deg",
                    "sharpness", "brightness", "exposure_us", "gain", "lens_dpt"])
        for r in rows:
            if len(r) >= 11:
                w.writerow(r)
            else:
                w.writerow(r + [locked.get("ExposureTime", ""), locked.get("AnalogueGain", ""),
                                locked.get("LensPosition", "")])


def _abort_rotor_scan(rotor):
    """Send immediate abort ('!') to UNO and drain short confirmation."""
    try:
        rotor.send("!")
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            line = rotor.readline(0.15)
            if line and line.startswith(("ABORTED", "DONE")):
                break
        rotor._drain(0.15)
    except Exception:                                                  # noqa: BLE001
        pass


def fast_scan(rotor, cam, out, step=20.0, speed=None, log=print, on_mark=None, should_abort=lambda: False):
    """Firmware v4 fast scan (Q): spin X360 then Y360, keep the frame closest to each mark.
    Returns (pictures, rows, capture_s, all_frames) with pictures = [(idx, axis, deg, rgb)]."""
    log(f"spacing: {rotor.ask(f'S{step}')}")
    if speed:
        log(f"step period: {rotor.ask(f'V{speed}')}")
    cam.start_recording()
    if not cam._wait_until(time.monotonic() + 0.15, should_abort):
        cam.stop_recording()
        return [], [], 0.0, []
    t_start = time.monotonic()
    rotor.send("Q")
    marks = []
    aborted_sent = False
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60:
        if should_abort():
            if not aborted_sent:
                aborted_sent = True
                _abort_rotor_scan(rotor)
            break
        line = rotor.readline(0.15)
        t = now_ns()
        if not line:
            continue
        if line.startswith("M "):
            _, idx, axis, deg = line.split()[:4]
            marks.append((int(idx), axis, float(deg), t))
            if on_mark:
                on_mark(len(marks), axis, float(deg))
        elif line.startswith(("DONE", "ABORTED")):
            break
        elif line.startswith("?"):
            raise RuntimeError("The UNO does not know the Q command: upload MUP_Rotor.ino v4.")
    time.sleep(0.05 if should_abort() else 0.1)
    frames = cam.stop_recording()
    capture_s = time.monotonic() - t_start
    if should_abort() or not frames:
        return [], [], capture_s, frames
    ft = np.array([f[0] for f in frames], dtype=np.int64)
    speed_map = {}
    for axis in ("X", "Y"):
        m = [x for x in marks if x[1] == axis]
        if len(m) > 2:
            speed_map[axis] = (m[-2][2] - m[1][2]) / max(1e-6, (m[-2][3] - m[1][3]) / 1e6)
    pics, rows = [], []
    for idx, axis, deg, t in marks:
        if should_abort():
            break
        j = int(np.argmin(np.abs(ft - t)))
        dt_ms = (ft[j] - t) / 1e6
        err = abs(dt_ms) * speed_map.get(axis, 0) if 0 < deg < 360 else 0.0
        a = frames[j][1]
        name = f"{idx:03d}_{axis}_{deg:05.1f}.jpg"
        Image.fromarray(a).save(os.path.join(out, name), quality=95)
        pics.append((idx, axis, deg, a, name))
        rows.append([idx, axis, deg, name, f"{dt_ms:+.1f}", f"{err:.1f}", f"{sharpness(a):.0f}", f"{a.mean():.0f}"])
    return pics, rows, capture_s, frames


def stop_scan(rotor, cam, out, step=20.0, log=print, on_picture=None, should_abort=lambda: False):
    """Stop-and-shoot cycle (G / CAP / K): slow, sharpest pictures."""
    log(f"spacing: {rotor.ask(f'S{step}')}")
    log(f"handshake: {rotor.ask('W1')}")
    rotor.send("G")
    pics, rows = [], []
    t_start = time.monotonic()
    last_rx = time.monotonic()
    while True:
        if should_abort():
            _abort_rotor_scan(rotor)
            break
        line = rotor.readline(0.15)
        if line is None:
            if time.monotonic() - last_rx > 120:
                raise TimeoutError("The UNO went quiet for 2 minutes")
            continue
        last_rx = time.monotonic()
        if line.startswith("CAP"):
            parts = line.split()
            idx, axis, deg = int(parts[1]), parts[2], float(parts[3])
            f = cam.frame_after(now_ns(), should_abort=should_abort)
            if should_abort() or f is None:
                _abort_rotor_scan(rotor)
                break
            _, a = f
            name = f"{idx:03d}_{axis}_{deg:05.1f}.jpg"
            Image.fromarray(a).save(os.path.join(out, name), quality=95)
            pics.append((idx, axis, deg, a, name))
            rows.append([idx, axis, deg, name, "", "0", f"{sharpness(a):.0f}", f"{a.mean():.0f}"])
            if on_picture:
                on_picture(pics[-1])
            if should_abort():
                _abort_rotor_scan(rotor)
                break
            rotor.send("K")
        elif line.startswith(("DONE", "ABORTED")):
            break
    return pics, rows, time.monotonic() - t_start


def max_precision_scan(rotor, cam, out, step=20.0, log=print, on_picture=None,
                       on_status=None, should_abort=lambda: False, per_frame_timeout: float = 5.0):
    """Stop-and-shoot cycle that re-calibrates framing and lighting/focus before EVERY frame (<=5s each)."""
    log(f"spacing: {rotor.ask(f'S{step}')}")
    log(f"handshake: {rotor.ask('W1')}")
    rotor.send("G")
    pics, rows = [], []
    t_start = time.monotonic()
    last_rx = time.monotonic()
    while True:
        if should_abort():
            _abort_rotor_scan(rotor)
            break
        line = rotor.readline(0.15)
        if line is None:
            if time.monotonic() - last_rx > 120:
                raise TimeoutError("The UNO went quiet for 2 minutes")
            continue
        last_rx = time.monotonic()
        if line.startswith("CAP"):
            parts = line.split()
            idx, axis, deg = int(parts[1]), parts[2], float(parts[3])
            if on_status:
                on_status(f"Calibrating & lighting {axis} {deg:.0f}° ({len(pics) + 1})...")
            frame_deadline = time.monotonic() + float(per_frame_timeout)
            st = cam.recalibrate_frame(timeout_s=float(per_frame_timeout), should_abort=should_abort)
            if should_abort():
                _abort_rotor_scan(rotor)
                break
            lk = st.get("locked", {}) if st else {}
            rem = max(0.0, frame_deadline - time.monotonic())
            f = None
            if rem > 0.12:
                f = cam.frame_after(now_ns(), timeout=min(0.6, rem), should_abort=should_abort)
            if f is None and not should_abort():
                # 5s budget expired or no settled frame decided: take the last frame and move on
                f = cam.last if cam.last is not None else cam.frame_after(0, timeout=0.5, should_abort=should_abort)
            if should_abort() or f is None:
                _abort_rotor_scan(rotor)
                break
            _, a = f
            name = f"{idx:03d}_{axis}_{deg:05.1f}.jpg"
            Image.fromarray(a).save(os.path.join(out, name), quality=95)
            pics.append((idx, axis, deg, a, name))
            rows.append([
                idx, axis, deg, name, "", "0",
                f"{sharpness(a):.0f}", f"{a.mean():.0f}",
                lk.get("ExposureTime", ""), lk.get("AnalogueGain", ""), lk.get("LensPosition", ""),
            ])
            if on_picture:
                on_picture(pics[-1])
            if should_abort():
                _abort_rotor_scan(rotor)
                break
            rotor.send("K")
        elif line.startswith(("DONE", "ABORTED")):
            break
    return pics, rows, time.monotonic() - t_start


def slip_check(pics, log=print):
    by = {(p[1], p[2]): p[3] for p in pics}
    for axis in ("X", "Y"):
        a0, a360 = by.get((axis, 0.0)), by.get((axis, 360.0))
        if a0 is not None and a360 is not None:
            s = similarity(a0, a360)
            log(f"slip check {axis}: 0 vs 360 similarity {s:.2f}"
                + ("" if s > 0.9 else " - CHECK: ball may not have turned a full 360 (slip)"))


def expected_pictures(step: float) -> int:
    return 2 * (round(360 / step) + 1)


def draw_ball_overlay(a: np.ndarray, b: ballprep.Ball | None, path: Path, note: str = "") -> None:
    """Save an image annotated with centre crosshair, detected ball circle, and header note."""
    im = Image.fromarray(a).convert("RGB")
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.line((w / 2 - 15, h / 2, w / 2 + 15, h / 2), fill=(0, 200, 255), width=2)
    d.line((w / 2, h / 2 - 15, w / 2, h / 2 + 15), fill=(0, 200, 255), width=2)
    if b:
        d.ellipse((b.x - b.r, b.y - b.r, b.x + b.r, b.y + b.r), outline=(0, 220, 0), width=3)
    if note:
        d.rectangle((0, 0, w, 22), fill=(0, 0, 0))
        d.text((6, 5), note, fill=(255, 255, 255))
    im.save(path, quality=92)


def calibrate_camera(cfg: dict, camera_index: int = 0, out_dir: Path | None = None,
                     log=print, should_abort=None) -> dict:
    """Two-step framing calibration: locate ball in wide view, re-frame to ball_fill, verify & save."""
    cfg = dict(cfg)
    out_dir = Path(out_dir) if out_dir else (Path(__file__).resolve().parents[1] / "config")
    out_dir.mkdir(parents=True, exist_ok=True)

    def check_abort():
        if should_abort and should_abort():
            raise RuntimeError("Calibration aborted by operator.")

    check_abort()
    wide_cfg = dict(cfg, cx=0.5, cy=0.5)
    cam = PiCamera(wide_cfg, camera_index, crop_override=0.50)
    try:
        cam.setup(sweep=False, log=lambda _m: None, should_abort=should_abort)
        check_abort()
        a = cam._fresh(0.5, should_abort=should_abort)
    finally:
        cam.close()
    check_abort()
    time.sleep(0.3)
    if a is None:
        raise RuntimeError("Wide camera capture timed out.")
    b = ballprep.find_ball(a, r_range=(0.09, 0.26), thorough=True)
    draw_ball_overlay(a, b, out_dir / "calibration_wide.jpg", "wide view: green = ball found")
    if b is None:
        raise RuntimeError("No ball found in the wide view (config/calibration_wide.jpg). Check light.")

    x0, y0, side, _ = cam.crop_box
    k = side / a.shape[1]
    sx, sy, sr = x0 + b.x * k, y0 + b.y * k, b.r * k
    full_w, full_h = cam.full
    fill = float(cfg.get("ball_fill", 0.75))
    new_side = 2 * sr / fill
    cfg.update(crop=round(float(new_side / full_h), 4), cx=round(float(sx / full_w), 4),
               cy=round(float(sy / full_h), 4))
    log(f"ball in sensor: centre ({sx:.0f}, {sy:.0f}) px, radius {sr:.0f} px -> "
        f"crop {cfg['crop']}, cx {cfg['cx']}, cy {cfg['cy']}")

    check_abort()
    cam = PiCamera(cfg, camera_index)
    try:
        cam.setup(sweep=False, log=lambda _m: None, should_abort=should_abort)
        check_abort()
        a = cam._fresh(0.5, should_abort=should_abort)
    finally:
        cam.close()
    check_abort()
    time.sleep(0.2)
    if a is None:
        raise RuntimeError("Framed camera capture timed out.")
    expected_r = fill / 2.0
    b = ballprep.find_ball(a, r_range=(expected_r * 0.65, expected_r * 1.35), thorough=True)
    if b is None:
        raise RuntimeError("Ball not found after re-framing; see config/calibration_wide.jpg")
    w = a.shape[1]
    off = float(np.hypot(b.x - w / 2, b.y - a.shape[0] / 2) / w)
    if off > 0.02:
        check_abort()
        x0, y0, side, _ = cam.crop_box
        k2 = side / w
        sx = x0 + b.x * k2
        sy = y0 + b.y * k2
        sr = b.r * k2
        new_side = 2 * sr / fill
        cfg.update(crop=round(float(new_side / full_h), 4), cx=round(float(sx / full_w), 4),
                   cy=round(float(sy / full_h), 4))
        time.sleep(0.2)
        cam = PiCamera(cfg, camera_index)
        try:
            cam.setup(sweep=False, log=lambda _m: None, should_abort=should_abort)
            check_abort()
            a = cam._fresh(0.5, should_abort=should_abort)
        finally:
            cam.close()
        if a is not None:
            b2 = ballprep.find_ball(a, r_range=(expected_r * 0.65, expected_r * 1.35), thorough=True)
            if b2 is not None:
                b = b2
                w = a.shape[1]
                off = float(np.hypot(b.x - w / 2, b.y - a.shape[0] / 2) / w)
    cfg["ball_radius_frac"] = round(float(b.r / w), 4)
    cfg["calibrated_at"] = datetime.now().isoformat(timespec="seconds")
    save_camera_config(cfg, out_dir / "camera.json")
    draw_ball_overlay(a, b, out_dir / "calibration_check.jpg",
                      f"ball fill {2 * b.r / w:.0%}, offset from centre {off:.1%}")
    log(f"framed picture {w} px: ball diameter {2 * b.r / w:.0%} of the picture, centre offset {off:.1%}")
    if off > 0.05:
        log("WARNING: ball more than 5 % off centre. Re-run calibration.")
    return cfg


def sys_exit(msg):
    print(msg)
    sys.exit(1)
