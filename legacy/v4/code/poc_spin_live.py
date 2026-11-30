#!/usr/bin/env python3
"""
ThangaBalls MUP / PoC capture - drives MUP_Rotor.ino (firmware v4) from the Raspberry Pi 5.

FAST SCAN (default, about 5 s per ball)
    The ball spins X360 then Y360 without stopping while the camera streams video. The UNO
    prints a mark every 20 ball degrees; this script keeps the video frame closest to each mark.
    38 pictures per ball (0, 20 ... 360 on each axis; the 360 frame is a slip check).

    python3 mup_capture.py                     fast scan
    python3 mup_capture.py --speed 900         faster motors (step period in us; 1000 default, 800 limit)
    python3 mup_capture.py --preview           live window on the Pi display during the scan
    python3 mup_capture.py --video             also save the whole scan as spin.mp4
    python3 mup_capture.py --mode fast         56 fps binned sensor (sharper angles, ~half the pixels)
    python3 mup_capture.py --stop              old stop-and-shoot cycle (slow, sharpest pictures)
    python3 mup_capture.py --test              one picture, focus and brightness report, no motion
    python3 mup_capture.py --test --crop 1     wide view, to find the ball; then set --cx / --cy

Close the Arduino Serial Monitor and any other camera program (rpicam-hello, open_camera.py) first.

Output: runs/<date_time>/
    NNN_<axis>_<deg>_DOME.jpg      one picture per mark, e.g. 000_X_000.0_DOME.jpg
    frames.csv                     index, axis, ball_deg, file, frame time offset (ms), angle error (deg) ...
    sheet_DOME.jpg                 contact sheet, row 1 = X, row 2 = Y
    spin.mp4                       with --video
"""
import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
from PIL import Image

try:
    import serial
except ImportError:
    sys.exit('pyserial missing: sudo apt install python3-serial')

BANNER = 'MUP rotor'
CLOCK = time.CLOCK_MONOTONIC          # replaced by the camera's clock when it differs


def now_ns():
    return time.clock_gettime_ns(CLOCK)


# ============================================================================= UNO
def find_port():
    ports = sorted(glob.glob('/dev/ttyACM*')) + sorted(glob.glob('/dev/ttyUSB*'))
    if not ports:
        sys.exit('No Arduino on /dev/ttyACM* or /dev/ttyUSB*. Is the UNO plugged into the Pi?')
    return ports[0]


class Rotor:
    def __init__(self, port):
        self.port = port
        try:
            self.s = serial.Serial(port, 115200, timeout=0.05)
        except serial.SerialException as e:
            sys.exit(f'Cannot open {port}: {e}\nClose the Arduino Serial Monitor (only one program can use the port).')
        self.banner = ''
        # Opening the port resets the UNO and it prints its banner. If it was missed, ask with H.
        for attempt, wait in ((None, 4.0), ('H', 2.0), ('H', 2.0)):
            if attempt:
                self.s.reset_input_buffer()
                self.send(attempt)
            t0 = time.time()
            while time.time() - t0 < wait:
                line = self.readline(0.5)
                if line and BANNER in line:
                    self.banner = line
                    print(line)
                    self._drain(0.6)
                    return
        sys.exit(f'The board on {port} did not answer as the MUP rotor. '
                 'Is MUP_Rotor.ino uploaded, and is the Serial Monitor closed?')

    def _drain(self, secs):
        t0 = time.time()
        while time.time() - t0 < secs:
            line = self.readline(0.2)
            if line:
                print('  ' + line)

    def readline(self, timeout):
        t0 = time.time()
        buf = b''
        while time.time() - t0 < timeout:
            buf += self.s.readline()
            if buf.endswith(b'\n'):
                break
        return buf.decode(errors='replace').strip() or None

    def send(self, cmd):
        self.s.write((cmd + '\n').encode())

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


# ============================================================================= cameras
class StreamCamera:
    """Common part: a thread keeps (time_ns, rgb array) of every frame while recording."""

    def __init__(self):
        self.frames = []
        self.recording = False
        self.running = False
        self.last = None
        self.cond = threading.Condition()
        self.fps = 0.0
        self.name = ''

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
        """First frame whose exposure started after t_ns (for stop-and-shoot)."""
        end = time.time() + timeout
        with self.cond:
            while time.time() < end:
                if self.last is not None and self.last[0] > t_ns:
                    return self.last
                self.cond.wait(0.05)
        return self.last


class PiCamera(StreamCamera):
    """Arducam Module 3 through Picamera2: square crop of the sensor around the ball, focus and
    exposure locked, frames timestamped with the sensor's own clock (exposure midpoint)."""

    def __init__(self, args):
        super().__init__()
        from picamera2 import Picamera2, Preview
        from libcamera import controls
        global CLOCK
        self.controls = controls
        self.cam = Picamera2(args.camera_index)
        props = self.cam.camera_properties
        if 'PixelArraySize' in props:
            full_w, full_h = props['PixelArraySize']
        elif 'PixelArrayReadableArea' in props:
            _, _, full_w, full_h = props['PixelArrayReadableArea']
        elif 'PixelArrayActiveAreas' in props and props['PixelArrayActiveAreas']:
            _, _, full_w, full_h = props['PixelArrayActiveAreas'][0]
        else:
            full_w, full_h = max(m['size'] for m in self.cam.sensor_modes)

        modes = sorted(self.cam.sensor_modes, key=lambda m: m['size'][0] * m['size'][1])
        mode = modes[-1] if args.mode == 'full' else next(
            (m for m in modes if m.get('fps', 0) >= 50 and m['size'][0] >= 1500), modes[-1])
        self.fps = min(float(mode.get('fps', 14)), args.fps or 999)

        side = int(full_h * min(1.0, args.crop)) // 2 * 2
        x = int(args.cx * full_w - side / 2)
        y = int(args.cy * full_h - side / 2)
        x = min(max(0, x), full_w - side)
        y = min(max(0, y), full_h - side)
        scale = mode['size'][1] / full_h                       # 1 for full res, 0.5 for binned
        out = int(min(side * scale, args.max_size)) // 16 * 16
        self.out_size = (out, out)

        cfg = self.cam.create_video_configuration(
            main={'size': (out, out), 'format': 'RGB888'},
            sensor={'output_size': mode['size'], 'bit_depth': mode.get('bit_depth', 10)},
            buffer_count=6,
            controls={'FrameRate': self.fps, 'ScalerCrop': (x, y, side, side)})
        self.cam.configure(cfg)
        if args.preview:
            for kind in (Preview.QTGL, Preview.QT):
                try:
                    self.cam.start_preview(kind, x=0, y=0, width=720, height=720)
                    break
                except Exception as e:                         # noqa: BLE001
                    print(f'preview {kind.name} failed: {e}')
        self.cam.start()
        time.sleep(0.8)

        # Which clock do the sensor timestamps use? Pick the one they agree with.
        ts = self.cam.capture_metadata()['SensorTimestamp']
        for clk in (time.CLOCK_MONOTONIC, getattr(time, 'CLOCK_BOOTTIME', time.CLOCK_MONOTONIC)):
            if 0 <= time.clock_gettime_ns(clk) - ts < 2_000_000_000:
                CLOCK = clk
                break
        self.name = (f'Pi camera, sensor {mode["size"][0]}x{mode["size"][1]} @ {self.fps:.0f} fps, '
                     f'crop {side}x{side} at ({x},{y}) -> {out}x{out} px')
        self.crop_box = (x, y, side, side)
        self.max_exposure = args.max_exposure
        self.af_range = getattr(args, 'af_range', 'full')
        self.lens_pos = None
        self.exp_us = 0
        self.gain = 1.0

    def _ensure_loop(self):
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def set_lens_position(self, dioptre):
        c = self.controls
        dioptre = float(max(0.0, min(15.0, dioptre)))
        self.cam.set_controls({'AfMode': c.AfModeEnum.Manual, 'LensPosition': dioptre})
        self.lens_pos = dioptre
        return self.lens_pos

    def sweep_focus(self, cx=0.501, cy=0.734, rad=0.254):
        """Contrast-AF focus sweep using ball ROI Laplacian sharpness."""
        self._ensure_loop()
        best_pos = self.lens_pos if self.lens_pos is not None else 5.0
        best_sharp = -1.0

        def measure(pos):
            self.set_lens_position(pos)
            time.sleep(0.16)
            frame = self.frame_after(now_ns(), timeout=1.5)
            if frame is None:
                return -1.0
            return roi_sharpness(frame[1], cx=cx, cy=cy, rad=rad)

        for pos in (1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0, 13.5, 15.0):
            s = measure(pos)
            if s > best_sharp:
                best_sharp, best_pos = s, pos

        fine_lo = max(0.0, best_pos - 1.5)
        fine_hi = min(15.0, best_pos + 1.5)
        pos = fine_lo
        while pos <= fine_hi + 1e-6:
            s = measure(round(pos, 2))
            if s > best_sharp:
                best_sharp, best_pos = s, round(pos, 2)
            pos += 0.4

        self.set_lens_position(best_pos)
        time.sleep(0.15)
        print(f'focus sweep best: lens {best_pos:.2f} dioptre, ball sharpness {best_sharp:.1f}')
        return best_pos, best_sharp

    def setup(self, auto_sweep=True):
        c = self.controls
        # Re-enable AE/AWB so calling Autofocus again re-meters exposure cleanly.
        ae_ctrl = {'AeEnable': True, 'AwbEnable': True}
        if hasattr(c, 'ExposureValue'):
            ae_ctrl['ExposureValue'] = -0.35
        try:
            self.cam.set_controls(ae_ctrl)
        except Exception:                                      # noqa: BLE001
            self.cam.set_controls({'AeEnable': True, 'AwbEnable': True})
        time.sleep(0.55)

        x, y, side, _ = self.crop_box
        af_win = (
            int(x + side * 0.20),
            int(y + side * 0.35),
            max(64, int(side * 0.60)),
            max(64, int(side * 0.55)),
        )
        af_ctrl = {'AfMode': c.AfModeEnum.Auto}
        range_map = {
            'full': getattr(c.AfRangeEnum, 'Full', None),
            'macro': getattr(c.AfRangeEnum, 'Macro', None),
            'normal': getattr(c.AfRangeEnum, 'Normal', None),
        }
        if hasattr(c, 'AfRangeEnum') and range_map.get(self.af_range) is not None:
            af_ctrl['AfRange'] = range_map[self.af_range]
        if hasattr(c, 'AfMeteringEnum') and hasattr(c, 'AfWindows'):
            af_ctrl['AfMetering'] = c.AfMeteringEnum.Windows
            af_ctrl['AfWindows'] = [af_win]

        try:
            try:
                self.cam.set_controls(af_ctrl)
            except Exception:                                  # noqa: BLE001
                self.cam.set_controls({'AfMode': c.AfModeEnum.Auto})
            ok = self.cam.autofocus_cycle()
        except Exception:                                      # noqa: BLE001  fixed-focus board
            ok = None
        time.sleep(0.3)

        md = self.cam.capture_metadata()
        exp, gain = md['ExposureTime'], md['AnalogueGain']
        # Short exposure freezes the spinning ball; make up the light with gain (max 16).
        new_exp = min(exp, self.max_exposure)
        new_gain = min(16.0, gain * exp / max(1, new_exp))
        lock = {'AeEnable': False, 'AwbEnable': False, 'ExposureTime': int(new_exp), 'AnalogueGain': new_gain}
        if 'ColourGains' in md:
            lock['ColourGains'] = md['ColourGains']
        lens_pos = md.get('LensPosition')
        if lens_pos is not None:
            lock['AfMode'] = c.AfModeEnum.Manual
            lock['LensPosition'] = float(lens_pos)
            self.lens_pos = float(lens_pos)
        self.exp_us = int(new_exp)
        self.gain = float(new_gain)
        self.cam.set_controls(lock)
        time.sleep(0.25)

        focus = {True: 'ok', False: 'NOT confirmed', None: 'fixed-focus board'}[ok]
        lens_str = f"{lens_pos:.2f}" if lens_pos is not None else "n/a"
        print(f"focus {focus} (lens {lens_str} dioptre); exposure {new_exp / 1000:.2f} ms, "
              f"gain {new_gain:.1f} (locked)")
        if gain * exp / max(1, new_exp) > 16:
            print('  WARNING: not enough light for the short exposure - pictures will be dark. '
                  'Add light or raise --max-exposure (more motion blur).')

        self._ensure_loop()
        if auto_sweep and lens_pos is not None:
            frame = self.frame_after(now_ns(), timeout=1.5)
            roi_s = roi_sharpness(frame[1]) if frame is not None else 0.0
            if (not ok) or roi_s < 18.0:
                print(f'  AF sharpness={roi_s:.1f} (<18 or unconfirmed); running contrast focus sweep...')
                self.sweep_focus()

    def _loop(self):
        while self.running:
            req = self.cam.capture_request()
            try:
                md = req.get_metadata()
                arr = req.make_array('main')[:, :, ::-1].copy()   # BGR in memory -> RGB
            finally:
                req.release()
            self._push(md['SensorTimestamp'] + md.get('ExposureTime', 0) * 500, arr)

    def close(self):
        self.running = False
        time.sleep(0.2)
        self.cam.stop()
        self.cam.close()


class SimCamera(StreamCamera):
    """Test stand-in: grey frames at a fixed rate, real timestamps. Used with --sim-camera."""

    def __init__(self, args):
        super().__init__()
        self.fps = 14.0 if args.mode == 'full' else 56.0
        self.out_size = (64, 64)
        self.name = f'simulated camera @ {self.fps:.0f} fps'

    def setup(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        n = 0
        while self.running:
            t = now_ns()
            self._push(t, np.full((64, 64, 3), n % 256, np.uint8))
            n += 1
            time.sleep(1 / self.fps)

    def close(self):
        self.running = False


class NoCamera(StreamCamera):
    name = 'none'

    def setup(self):
        pass

    def close(self):
        pass


# ============================================================================= images
def sharpness(a):
    g = a.astype(np.float32).mean(axis=2)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def roi_sharpness(a, cx=0.501, cy=0.734, rad=0.254):
    h, w = a.shape[:2]
    r = max(24, int(round(min(h, w) * rad)))
    x1 = max(0, int(round(w * cx)) - r)
    x2 = min(w, int(round(w * cx)) + r)
    y1 = max(0, int(round(h * cy)) - r)
    y2 = min(h, int(round(h * cy)) + r)
    patch = a[y1:y2, x1:x2]
    if patch.size < 64:
        return sharpness(a)
    return sharpness(patch)


def similarity(a, b):
    """0..1, 1 = identical. Normalised correlation of small grey thumbnails."""
    x = np.asarray(Image.fromarray(a).convert('L').resize((96, 96)), dtype=np.float32).ravel()
    y = np.asarray(Image.fromarray(b).convert('L').resize((96, 96)), dtype=np.float32).ravel()
    x -= x.mean()
    y -= y.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / d) if d else 0.0


def contact_sheet(rows, path, tile=160):
    rows = [r for r in rows if r]
    if not rows:
        return
    cols = max(len(r) for r in rows)
    sheet = Image.new('RGB', (cols * tile, len(rows) * tile), (20, 20, 20))
    for ri, r in enumerate(rows):
        for ci, p in enumerate(r):
            sheet.paste(Image.open(p).resize((tile, tile)), (ci * tile, ri * tile))
    sheet.save(path, quality=90)


def save_video(frames, path, fps):
    if not frames or not shutil.which('ffmpeg'):
        print('video skipped (no frames or no ffmpeg)')
        return
    h, w = frames[0][1].shape[:2]
    p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', f'{w}x{h}', '-r', f'{fps:.2f}', '-i', '-', '-c:v', 'libx264',
                          '-preset', 'veryfast', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    for _, a in frames:
        p.stdin.write(np.ascontiguousarray(a).tobytes())
    p.stdin.close()
    p.wait()
    print('video', path)


def write_outputs(out, picks, by_axis_paths, rows):
    with open(os.path.join(out, 'frames.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['index', 'axis', 'ball_deg', 'light', 'file', 'frame_offset_ms', 'angle_error_deg',
                    'sharpness', 'brightness'])
        w.writerows(rows)
    contact_sheet([by_axis_paths.get('X', []), by_axis_paths.get('Y', [])], os.path.join(out, 'sheet_DOME.jpg'))
    for axis in ('X', 'Y'):
        a0, a360 = picks.get((axis, 0.0)), picks.get((axis, 360.0))
        if a0 is not None and a360 is not None:
            s = similarity(a0, a360)
            verdict = 'ball came back to its start' if s > 0.9 else \
                      'CHECK: the ball may not have turned a full 360 (slip, stall, or calibrate with C)'
            print(f'slip check {axis}: 0 vs 360 similarity {s:.2f} -> {verdict}')


# ============================================================================= runs
def run_test(cam, args):
    cam.setup()
    t, a = cam.frame_after(now_ns())
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'test.jpg')
    Image.fromarray(a).save(path, quality=95)
    b = float(a.mean())
    print(f'{cam.name}\nsaved {path} ({a.shape[1]} x {a.shape[0]} px)')
    print(f'sharpness {sharpness(a):.0f}   brightness {b:.0f} / 255')
    if b > 225:
        print('  too bright: lower --max-exposure or the light.')
    elif b < 40:
        print('  too dark: check the LED rings, or raise --max-exposure.')
    print('Ball not centred? Run with --crop 1 to see more, then set --cx / --cy (0..1 across / down).')


def run_fast(rotor, cam, args, out):
    if 'v4' not in rotor.banner:
        print('WARNING: the UNO banner does not say v4. Upload MUP_Rotor.ino v4 for the fast scan.')
    print(f'camera: {cam.name}')
    cam.setup()
    print('spacing:', rotor.ask(f'S{args.step}'))
    if args.speed:
        print('fast step period us:', rotor.ask(f'V{args.speed}'))
    marks_expected = 2 * (round(360 / args.step) + 1)

    cam.start_recording()
    time.sleep(0.15)                                           # some frames before the first mark
    rotor.send('Q')
    marks, done_ms, t0 = [], None, time.time()
    try:
        while time.time() - t0 < 60:
            line = rotor.readline(5)
            t = now_ns()
            if not line:
                continue
            if line.startswith('M '):
                _, idx, axis, deg = line.split()[:4]
                marks.append((int(idx), axis, float(deg), t))
                print(f'\r{len(marks):3d}/{marks_expected}  {axis} {float(deg):5.1f}', end='', flush=True)
            elif line.startswith('DONE'):
                parts = line.split()
                done_ms = int(parts[2]) if len(parts) > 2 else None
                break
            elif line.startswith('ABORTED'):
                print('\n' + line)
                break
            elif line.startswith('?'):
                sys.exit('\nThe UNO does not know the Q command: upload MUP_Rotor.ino v4.')
            elif line.startswith(('SCAN', 'T ')):
                pass
            else:
                print('\nUNO:', line)
    except KeyboardInterrupt:
        rotor.send('!')
        print('\naborted')
    time.sleep(0.1)
    frames = cam.stop_recording()
    print(f'\nscan {done_ms / 1000:.2f} s (UNO clock), {len(marks)} marks, {len(frames)} video frames'
          if done_ms else f'\n{len(marks)} marks, {len(frames)} video frames')

    if not frames:
        _write_marks_only(out, marks)
        return
    ft = np.array([f[0] for f in frames], dtype=np.int64)
    if len(ft) > 1:
        print(f'camera ran at {1e9 / np.median(np.diff(ft)):.1f} fps')

    # ball speed per axis (deg per ms), from the marks themselves
    speed = {}
    for axis in ('X', 'Y'):
        m = [x for x in marks if x[1] == axis]
        if len(m) > 2:
            speed[axis] = (m[-2][2] - m[1][2]) / max(1e-6, (m[-2][3] - m[1][3]) / 1e6)

    picks, rows, paths, jobs = {}, [], {}, []
    with ThreadPoolExecutor(4) as pool:
        for idx, axis, deg, t in marks:
            j = int(np.argmin(np.abs(ft - t)))
            dt_ms = (ft[j] - t) / 1e6
            err = abs(dt_ms) * speed.get(axis, 0) if 0 < deg < 360 else 0.0   # 0 and 360: ball is still
            a = frames[j][1]
            name = f'{idx:03d}_{axis}_{deg:05.1f}_DOME.jpg'
            p = os.path.join(out, name)
            jobs.append(pool.submit(Image.fromarray(a).save, p, quality=95))
            paths.setdefault(axis, []).append(p)
            picks[(axis, deg)] = a
            rows.append([idx, axis, deg, 'DOME', name, f'{dt_ms:+.1f}', f'{err:.1f}',
                         f'{sharpness(a):.0f}', f'{a.mean():.0f}'])
        for j in jobs:
            j.result()

    errs = [float(r[6]) for r in rows]
    print(f'angle error of the picked frames: mean {np.mean(errs):.1f} deg, worst {max(errs):.1f} deg'
          + ('  (fine for 20 deg spacing)' if max(errs) <= args.step / 2 else
             '  - large: use --mode fast for more frames per second'))
    if len(marks) != marks_expected:
        print(f'WARNING: {len(marks)} marks, {marks_expected} expected.')
    write_outputs(out, picks, paths, rows)
    if args.video:
        save_video(frames, os.path.join(out, 'spin.mp4'), cam.fps)


def _write_marks_only(out, marks):
    with open(os.path.join(out, 'frames.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['index', 'axis', 'ball_deg', 'light', 'file'])
        w.writerows([[i, a, d, 'DOME', ''] for i, a, d, _ in marks])


def run_stop(rotor, cam, args, out):
    print(f'camera: {cam.name}')
    cam.setup()
    print('spacing:', rotor.ask(f'S{args.step}'))
    print('handshake:', rotor.ask('W1'))
    expected = 2 * (round(360 / args.step) + 1)
    if args.video and not isinstance(cam, NoCamera):
        cam.start_recording()
    rotor.send('G')
    picks, rows, paths, t0 = {}, [], {}, time.time()
    try:
        while True:
            line = rotor.readline(120)
            if line is None:
                raise TimeoutError('The UNO went quiet for 2 minutes')
            if line.startswith('CAP'):
                parts = line.split()
                idx, axis, deg = int(parts[1]), parts[2], float(parts[3])
                name = ''
                if not isinstance(cam, NoCamera):
                    _, a = cam.frame_after(now_ns())
                    name = f'{idx:03d}_{axis}_{deg:05.1f}_DOME.jpg'
                    p = os.path.join(out, name)
                    Image.fromarray(a).save(p, quality=95)
                    paths.setdefault(axis, []).append(p)
                    picks[(axis, deg)] = a
                    rows.append([idx, axis, deg, 'DOME', name, '', '0', f'{sharpness(a):.0f}', f'{a.mean():.0f}'])
                else:
                    rows.append([idx, axis, deg, 'DOME', '', '', '', '', ''])
                print(f'\r{len(rows):3d}/{expected}  {axis} {deg:5.1f}', end='', flush=True)
                rotor.send('K')
            elif line.startswith(('DONE', 'ABORTED')):
                print(f'\n{line} in {time.time() - t0:.1f} s')
                break
    except KeyboardInterrupt:
        rotor.send('!')
        print('\naborted')
    frames = cam.stop_recording() if args.video and not isinstance(cam, NoCamera) else []
    write_outputs(out, picks, paths, rows)
    if args.video and frames:
        save_video(frames, os.path.join(out, 'spin.mp4'), cam.fps)


def _resolve_default_model_dir(models_root):
    if not os.path.isdir(models_root):
        return None
    for name in ('padim_resnet18_axis', 'padim_resnet18_global'):
        cand = os.path.join(models_root, name)
        if os.path.isfile(os.path.join(cand, 'model_manifest.json')):
            return cand
    for name in sorted(os.listdir(models_root)):
        cand = os.path.join(models_root, name)
        if os.path.isfile(os.path.join(cand, 'model_manifest.json')):
            return cand
    return None


def main():
    ap = argparse.ArgumentParser(description='ThangaBalls MUP capture (firmware v4)')
    ap.add_argument('--stop', action='store_true', help='stop-and-shoot cycle instead of the fast scan')
    ap.add_argument('--speed', type=int, default=None,
                    help='fast scan step period in us (firmware default 1000; 900 / 850 / 800 are faster)')
    ap.add_argument('--step', type=float, default=20.0, help='ball degrees between pictures (default 20)')
    ap.add_argument('--mode', choices=('full', 'fast'), default='full',
                    help='full = 12 MP sensor ~14 fps (more pixels); fast = binned ~56 fps (exact angles)')
    ap.add_argument('--fps', type=float, default=None, help='cap the camera frame rate')
    ap.add_argument('--max-exposure', type=int, default=2500,
                    help='longest exposure in us; shorter freezes the spinning ball (default 2500)')
    ap.add_argument('--af-range', choices=('full', 'macro', 'normal'), default='full',
                    help='autofocus search range (default full)')
    ap.add_argument('--crop', type=float, default=0.30, help='square crop side, fraction of the sensor height (default 0.30)')
    ap.add_argument('--cx', type=float, default=0.5, help='crop centre across the view, 0..1')
    ap.add_argument('--cy', type=float, default=0.5, help='crop centre down the view, 0..1')
    ap.add_argument('--max-size', type=int, default=800, help='largest saved picture side in px (default 800)')
    ap.add_argument('--preview', action='store_true', help='live window on the Pi display')
    ap.add_argument('--video', action='store_true', help='also save the scan as spin.mp4')
    ap.add_argument('--no-video', action='store_true', help='disable automatic spin.mp4 recording in dashboard mode')
    ap.add_argument('--test', action='store_true', help='one picture with focus/brightness report, no motion')
    ap.add_argument('--no-camera', action='store_true', help='UNO link and motion only')
    ap.add_argument('--camera-index', type=int, default=0)
    ap.add_argument('--port', default=None, help='Arduino serial port (found automatically)')
    ap.add_argument('--out', default='runs')
    ap.add_argument('--dashboard', '--gui', action='store_true', help='open the live PyQt5 inspection dashboard')
    ap.add_argument('--no-dashboard', '--no-gui', action='store_true', help='run CLI capture without the PyQt5 dashboard')
    ap.add_argument('--inspect', action='store_true', help='auto-start spin + capture + live PaDiM inspection in dashboard')
    ap.add_argument('--auto-start', action='store_true', help='immediately start spin + capture when dashboard opens')
    ap.add_argument('--model-dir', default=None, help='trained PaDiM model directory (auto-selected if omitted)')
    ap.add_argument('--backend', choices=('auto', 'onnx', 'torch'), default='auto', help='inference backend')
    ap.add_argument('--min-anomalous-frames', type=int, default=2,
                    help='minimum anomalous frames before marking ball defective (default 2)')
    ap.add_argument('--severe-factor', type=float, default=1.5,
                    help='single-frame score/threshold ratio that forces defective decision')
    ap.add_argument('--ball-id', default=None, help='optional ball identifier recorded in inspection report')
    ap.add_argument('--quick', action='store_true', help=argparse.SUPPRESS)       # old flag, ignored
    ap.add_argument('--sim-camera', action='store_true', help=argparse.SUPPRESS)  # test only
    args = ap.parse_args()

    if not 1 <= args.step <= 90 or abs(360 / args.step - round(360 / args.step)) > 1e-6:
        sys.exit(f'--step {args.step}: use a spacing that divides 360 (10, 15, 20, 30, 45, 60, 90)')

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    has_display = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
    use_dashboard = bool(
        not args.test
        and not args.no_camera
        and not args.no_dashboard
        and (args.dashboard or args.inspect or has_display)
    )
    if use_dashboard:
        args.preview = False
        args.video = not args.no_video
        if args.inspect:
            args.auto_start = True

    if args.no_camera:
        cam = NoCamera()
    elif args.sim_camera:
        cam = SimCamera(args)
    else:
        try:
            cam = PiCamera(args)
        except Exception as e:                                 # noqa: BLE001
            sys.exit(f'Pi camera did not start: {e}\nClose rpicam-hello / open_camera.py and try again.')

    try:
        if use_dashboard:
            from PyQt5 import QtWidgets
            from inspection_gui import launch_inspection_gui

            app = QtWidgets.QApplication(sys.argv)
            cam.setup()
            try:
                rotor = Rotor(args.port or find_port())
            except SystemExit as exc:
                print(f'[WARN] {exc}')
                rotor = None
            model_dir = args.model_dir or _resolve_default_model_dir(os.path.join(script_dir, 'models'))
            try:
                exit_code = launch_inspection_gui(
                    cam=cam,
                    size=getattr(cam, 'out_size', (768, 768)),
                    uno=rotor,
                    args=args,
                    model_dir=model_dir,
                )
            finally:
                if rotor:
                    rotor.close()
            sys.exit(exit_code)

        if args.test:
            run_test(cam, args)
            return
        rotor = Rotor(args.port or find_port())
        out = os.path.join(args.out, datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(out, exist_ok=True)
        try:
            (run_stop if args.stop else run_fast)(rotor, cam, args, out)
            print('saved to', out)
        finally:
            rotor.close()
    finally:
        cam.close()


if __name__ == '__main__':
    main()
