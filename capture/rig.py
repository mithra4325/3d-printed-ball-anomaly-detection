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

import numpy as np
from PIL import Image

from thangaball import ballprep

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
def sharpness(a: np.ndarray) -> float:
    g = a.astype(np.float32).mean(axis=2)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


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
        self.cond = threading.Condition()
        self.fps = 0.0
        self.name = ""
        self.out_size = (0, 0)
        self.radius_frac = None

    def _push(self, t_ns, arr):
        with self.cond:
            self.last = (t_ns, arr)
            if self.recording:
                self.frames.append((t_ns, arr))
            self.cond.notify_all()

    def start_recording(self):
        with self.cond:
            self.frames = []
            self.recording = True

    def stop_recording(self):
        with self.cond:
            self.recording = False
            return list(self.frames)

    def frame_after(self, t_ns, timeout=2.0):
        end = time.time() + timeout
        with self.cond:
            while time.time() < end:
                if self.last is not None and self.last[0] > t_ns:
                    return self.last
                self.cond.wait(0.05)
        return self.last

    def settings(self) -> dict:
        return {"camera": self.name}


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

    def _fresh(self, settle=0.15):
        time.sleep(settle)
        f = self.frame_after(now_ns(), timeout=1.5)
        return None if f is None else f[1]

    def set_lens_position(self, dioptre):
        c = self.controls
        dioptre = float(max(0.0, min(15.0, dioptre)))
        self.cam.set_controls({"AfMode": c.AfModeEnum.Manual, "LensPosition": dioptre})
        self.lens_pos = dioptre
        self.locked["LensPosition"] = round(dioptre, 3)
        return dioptre

    def sweep_focus(self):
        """Contrast focus sweep, sharpness measured on the ball only. Locks the best position."""
        self._ensure_loop()
        best_pos, best = (self.lens_pos or 5.0), -1.0

        def measure(pos):
            self.set_lens_position(pos)
            a = self._fresh(0.16)
            return -1.0 if a is None else sharpness(ball_roi(a, self.radius_frac)[0])

        for pos in (1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0, 13.5, 15.0):
            s = measure(pos)
            if s > best:
                best, best_pos = s, pos
        pos = max(0.0, best_pos - 1.5)
        while pos <= min(15.0, best_pos + 1.5) + 1e-6:
            s = measure(round(pos, 2))
            if s > best:
                best, best_pos = s, round(pos, 2)
            pos += 0.3
        self.set_lens_position(best_pos)
        return best_pos, best

    def setup(self, sweep: bool = True, log=print):
        """Autofocus -> focus sweep on the ball -> exposure to target ball brightness -> lock all."""
        c = self.controls
        target = float(self.cfg.get("target_brightness", 125))
        max_exp = int(self.cfg.get("max_exposure_us", 2500))
        self.cam.set_controls({"AeEnable": True, "AwbEnable": True})
        self._ensure_loop()
        time.sleep(0.8)

        # 1. autofocus (full range, window on the picture centre where the ball is after calibration)
        x, y, side, _ = self.crop_box
        try:
            af = {"AfMode": c.AfModeEnum.Auto}
            if hasattr(c, "AfRangeEnum"):
                af["AfRange"] = c.AfRangeEnum.Full
            if hasattr(c, "AfMeteringEnum"):
                af["AfMetering"] = c.AfMeteringEnum.Windows
                af["AfWindows"] = [(int(x + side * 0.3), int(y + side * 0.3), int(side * 0.4), int(side * 0.4))]
            self.cam.set_controls(af)
            self.cam.autofocus_cycle()
        except Exception as e:                                        # noqa: BLE001
            log(f"autofocus skipped: {e}")
        md = self.cam.capture_metadata()
        if md.get("LensPosition") is not None:
            self.set_lens_position(md["LensPosition"])
        if sweep:
            pos, s = self.sweep_focus()
            log(f"focus locked at {pos:.2f} dioptre (ball sharpness {s:.0f})")

        # 2. exposure: start from AE, cap to max_exposure, then scale until the BALL hits the target
        md = self.cam.capture_metadata()
        exp, gain = float(md["ExposureTime"]), float(md["AnalogueGain"])
        colour = md.get("ColourGains")
        light = exp * gain                                            # exposure x gain = brightness
        exp = min(exp, max_exp)
        gain = min(16.0, light / exp)
        lock = {"AeEnable": False, "AwbEnable": False}
        if colour:
            lock["ColourGains"] = tuple(colour)
        for _ in range(4):
            self.cam.set_controls({**lock, "ExposureTime": int(exp), "AnalogueGain": float(gain)})
            a = self._fresh(0.35)
            if a is None:
                break
            b = float(ball_roi(a, self.radius_frac)[0].mean())
            if abs(b - target) < 6 or b < 1:
                break
            light = exp * gain * target / max(b, 1.0)
            exp = min(max_exp, light)                                 # prefer exposure, then gain
            gain = float(min(16.0, max(1.0, light / exp)))
        self.locked.update({"ExposureTime": int(exp), "AnalogueGain": round(gain, 3),
                            "ColourGains": [round(v, 4) for v in colour] if colour else None})
        a = self._fresh(0.3)
        ball_b = float(ball_roi(a, self.radius_frac)[0].mean()) if a is not None else float("nan")
        log(f"exposure {exp / 1000:.2f} ms, gain {gain:.2f}, ball brightness {ball_b:.0f} (target {target:.0f}) - locked")
        if gain >= 8:
            log("WARNING: gain >= 8 adds noise that the model reads as anomaly. Add light (DC LED supply).")
        return self.settings()

    def settings(self) -> dict:
        return {"camera": self.name, "crop": self.cfg.get("crop"), "cx": self.cfg.get("cx"),
                "cy": self.cfg.get("cy"), "mode": self.cfg.get("mode"), "out_size": list(self.out_size),
                "locked": dict(self.locked)}

    def _loop(self):
        while self.running:
            req = self.cam.capture_request()
            try:
                md = req.get_metadata()
                arr = req.make_array("main")[:, :, ::-1].copy()       # BGR -> RGB
            finally:
                req.release()
            self._push(md["SensorTimestamp"] + md.get("ExposureTime", 0) * 500, arr)

    def close(self):
        self.running = False
        time.sleep(0.2)
        self.cam.stop()
        self.cam.close()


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

    def setup(self, sweep=True, log=print):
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
def flicker_test(cam: StreamCamera, n: int = 100, log=print) -> dict:
    """Still ball, locked settings: brightness of the ball over n frames."""
    vals = []
    t_last = 0
    while len(vals) < n:
        f = cam.frame_after(t_last, timeout=2.0)
        if f is None:
            break
        t_last = f[0]
        vals.append(float(ball_roi(f[1], cam.radius_frac)[0].mean()))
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
            w.writerow(r + [locked.get("ExposureTime", ""), locked.get("AnalogueGain", ""),
                            locked.get("LensPosition", "")])


def fast_scan(rotor, cam, out, step=20.0, speed=None, log=print, on_mark=None, should_abort=lambda: False):
    """Firmware v4 fast scan (Q): spin X360 then Y360, keep the frame closest to each mark.
    Returns (pictures, rows, capture_s, all_frames) with pictures = [(idx, axis, deg, rgb)]."""
    log(f"spacing: {rotor.ask(f'S{step}')}")
    if speed:
        log(f"step period: {rotor.ask(f'V{speed}')}")
    cam.start_recording()
    time.sleep(0.15)
    t_start = time.monotonic()
    rotor.send("Q")
    marks = []
    t0 = time.time()
    while time.time() - t0 < 60:
        line = rotor.readline(5)
        t = now_ns()
        if should_abort():
            rotor.send("!")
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
    time.sleep(0.1)
    frames = cam.stop_recording()
    capture_s = time.monotonic() - t_start
    if not frames:
        return [], [], capture_s, frames
    ft = np.array([f[0] for f in frames], dtype=np.int64)
    speed_map = {}
    for axis in ("X", "Y"):
        m = [x for x in marks if x[1] == axis]
        if len(m) > 2:
            speed_map[axis] = (m[-2][2] - m[1][2]) / max(1e-6, (m[-2][3] - m[1][3]) / 1e6)
    pics, rows = [], []
    for idx, axis, deg, t in marks:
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
    while True:
        line = rotor.readline(120)
        if line is None:
            raise TimeoutError("The UNO went quiet for 2 minutes")
        if line.startswith("CAP"):
            parts = line.split()
            idx, axis, deg = int(parts[1]), parts[2], float(parts[3])
            _, a = cam.frame_after(now_ns())
            name = f"{idx:03d}_{axis}_{deg:05.1f}.jpg"
            Image.fromarray(a).save(os.path.join(out, name), quality=95)
            pics.append((idx, axis, deg, a, name))
            rows.append([idx, axis, deg, name, "", "0", f"{sharpness(a):.0f}", f"{a.mean():.0f}"])
            if on_picture:
                on_picture(pics[-1])
            rotor.send("!" if should_abort() else "K")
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


def sys_exit(msg):
    print(msg)
    sys.exit(1)
