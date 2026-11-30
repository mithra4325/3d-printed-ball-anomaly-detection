#!/usr/bin/env python3
"""
ThangaBalls MUP / PoC capture - drives MUP_Rotor.ino (firmware v3.1) and takes one picture per stop.

Cycle (firmware v3.1): X360 on the fixed pair, then Y360 on the lifted pair. Each axis once.
Default stop spacing: 20 ball degrees  ->  19 stops per axis (0, 20, ... 360), 38 frames per ball.
The 360 frame of each axis should look like its 0 frame; the script compares them as a slip check.

Run it on the Raspberry Pi 5 with the UNO on USB:
    python3 mup_capture.py                 full run, 20 deg stops
    python3 mup_capture.py --test          one picture, reports focus and brightness, no motion
    python3 mup_capture.py --no-camera     UNO link and cycle only (no pictures)
    python3 mup_capture.py --step 30       another spacing (must divide 360)
    python3 mup_capture.py --cx 0.42 --cy 0.60 --crop 0.35   move / resize the crop onto the ball
Close the Arduino Serial Monitor and any other camera program (rpicam-hello, open_camera.py) first.

Output: runs/<date_time>/
    NNN_<axis>_<deg>_<light>.jpg     one crop per stop, e.g. 000_X_000.0_DOME.jpg
    frames.csv                       index, axis, ball_deg, light, file, sharpness, brightness, time
    sheet_<light>.jpg                contact sheet, one row per axis
"""
import argparse
import csv
import glob
import os
import sys
import time
from datetime import datetime

import numpy as np
from PIL import Image

try:
    import serial
except ImportError:
    sys.exit('pyserial missing: sudo apt install python3-serial')

BANNER = 'MUP rotor'


# ----------------------------------------------------------------------------- UNO
def find_port():
    ports = sorted(glob.glob('/dev/ttyACM*')) + sorted(glob.glob('/dev/ttyUSB*'))
    if not ports:
        sys.exit('No Arduino on /dev/ttyACM* or /dev/ttyUSB*. Is the UNO plugged into the Pi?')
    return ports[0]


class Rotor:
    def __init__(self, port):
        self.port = port
        try:
            self.s = serial.Serial(port, 115200, timeout=0.2)
        except serial.SerialException as e:
            sys.exit(f'Cannot open {port}: {e}\nClose the Arduino Serial Monitor (only one program can use the port).')
        # Opening the port resets the UNO and it prints its banner. If the banner was missed
        # (no reset, or it came before we listened), ask for it again with H.
        for attempt, wait in ((None, 4.0), ('H', 2.0), ('H', 2.0)):
            if attempt:
                self.s.reset_input_buffer()
                self.send(attempt)
            t0 = time.time()
            while time.time() - t0 < wait:
                line = self.readline(0.5)
                if line and BANNER in line:
                    print(line)
                    self._drain(0.6)           # the rest of the help text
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


# ----------------------------------------------------------------------------- cameras
class NoCamera:
    name = 'none'

    def setup(self):
        pass

    def grab(self):
        return None

    def close(self):
        pass


class PiCamera:
    """Arducam Module 3 / Pi camera through Picamera2, full 12 MP stills, focus and exposure locked."""
    name = 'Pi camera (Picamera2)'

    def __init__(self, index):
        from picamera2 import Picamera2
        from libcamera import controls
        self.controls = controls
        self.cam = Picamera2(index)
        size = self.cam.camera_properties['PixelArraySize']
        self.cam.configure(self.cam.create_still_configuration(main={'size': size, 'format': 'RGB888'},
                                                               buffer_count=2))
        self.cam.start()
        time.sleep(1.0)

    def setup(self):
        c = self.controls
        try:
            self.cam.set_controls({'AfMode': c.AfModeEnum.Auto})
            ok = self.cam.autofocus_cycle()
        except Exception:                                   # noqa: BLE001  fixed-focus board
            ok = None
        time.sleep(0.5)
        md = self.cam.capture_metadata()
        lock = {'AeEnable': False, 'AwbEnable': False,
                'ExposureTime': md['ExposureTime'], 'AnalogueGain': md['AnalogueGain']}
        if 'ColourGains' in md:
            lock['ColourGains'] = md['ColourGains']
        self.cam.set_controls(lock)
        time.sleep(0.3)
        focus = {True: 'ok', False: 'NOT confirmed', None: 'fixed-focus board'}[ok]
        print(f"focus {focus}, lens {md.get('LensPosition', 0):.2f} dioptre, "
              f"exposure {md['ExposureTime'] / 1000:.1f} ms, gain {md['AnalogueGain']:.2f} (locked)")

    def grab(self):
        rgb = self.cam.capture_array('main')[:, :, ::-1]    # Picamera2 'RGB888' is BGR in memory
        return Image.fromarray(np.ascontiguousarray(rgb))

    def close(self):
        self.cam.stop()
        self.cam.close()


class WebCam:
    name = 'USB webcam'

    def __init__(self, index):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            sys.exit(f'USB webcam {index} did not open.')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    def setup(self):
        for _ in range(10):                                 # let auto-exposure settle
            self.cap.read()

    def grab(self):
        for _ in range(3):                                  # drop stale buffered frames
            self.cap.grab()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError('webcam read failed')
        return Image.fromarray(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB))

    def close(self):
        self.cap.release()


# ----------------------------------------------------------------------------- images
def crop(img, frac, cx, cy):
    """Square crop, side = frac x frame height, centred at (cx, cy) as fractions of the frame."""
    w, h = img.size
    side = int(h * frac)
    x0 = int(cx * w - side / 2)
    y0 = int(cy * h - side / 2)
    x0 = min(max(0, x0), w - side)
    y0 = min(max(0, y0), h - side)
    return img.crop((x0, y0, x0 + side, y0 + side))


def sharpness(img):
    g = np.asarray(img.convert('L'), dtype=np.float32)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def brightness(img):
    return float(np.asarray(img.convert('L')).mean())


def similarity(a, b):
    """0..1, 1 = identical. Rough: normalised correlation of small grey thumbnails."""
    x = np.asarray(a.convert('L').resize((96, 96)), dtype=np.float32).ravel()
    y = np.asarray(b.convert('L').resize((96, 96)), dtype=np.float32).ravel()
    x -= x.mean()
    y -= y.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / d) if d else 0.0


def contact_sheet(rows, path, tile=160):
    """rows: list of lists of image paths, one list per axis."""
    rows = [r for r in rows if r]
    if not rows:
        return
    cols = max(len(r) for r in rows)
    sheet = Image.new('RGB', (cols * tile, len(rows) * tile), (20, 20, 20))
    for ri, r in enumerate(rows):
        for ci, p in enumerate(r):
            sheet.paste(Image.open(p).resize((tile, tile)), (ci * tile, ri * tile))
    sheet.save(path, quality=90)


# ----------------------------------------------------------------------------- run
def run_test(cam, args):
    cam.setup()
    img = cam.grab()
    c = crop(img, args.crop, args.cx, args.cy)
    os.makedirs(args.out, exist_ok=True)
    full = os.path.join(args.out, 'test_full.jpg')
    cut = os.path.join(args.out, 'test_crop.jpg')
    img.save(full, quality=92)
    c.save(cut, quality=95)
    b = brightness(c)
    print(f'saved {full} and {cut} ({c.size[0]} x {c.size[1]} px)')
    print(f'sharpness {sharpness(c):.0f}   brightness {b:.0f} / 255')
    if b > 225:
        print('  too bright: the ball is near white. Lower the light or use a darker background.')
    elif b < 40:
        print('  too dark: check the LED rings are on.')
    print('Open test_full.jpg: if the ball is not in the middle, move the camera or pass --cx / --cy.')


def run_cycle(rotor, cam, args):
    expected = 2 * (round(360 / args.step) + 1)
    out = os.path.join(args.out, datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=True)

    print(f'camera: {cam.name}')
    cam.setup()
    print(f'stop spacing: {rotor.ask(f"S{args.step}")}')
    print(f'handshake: {rotor.ask("W1")}')
    print(f'cycle: X360 then Y360, {expected} frames expected')

    rotor.send('G')
    rows, by_axis, first_last = [], {}, {}
    t0 = time.time()
    try:
        while True:
            line = rotor.readline(120)
            if line is None:
                raise TimeoutError('The UNO went quiet for 2 minutes')
            if line.startswith('CAP'):
                parts = line.split()
                idx, axis, deg = int(parts[1]), parts[2], float(parts[3])
                light = parts[4] if len(parts) > 4 else 'DOME'
                img = cam.grab()
                name = f'{idx:03d}_{axis}_{deg:05.1f}_{light}.jpg'
                sharp = bright = ''
                if img is not None:
                    c = crop(img, args.crop, args.cx, args.cy)
                    c.save(os.path.join(out, name), quality=95)
                    by_axis.setdefault(axis, []).append(os.path.join(out, name))
                    sharp, bright = f'{sharpness(c):.0f}', f'{brightness(c):.0f}'
                    if deg == 0 or abs(deg - 360) < 1e-6:
                        first_last.setdefault(axis, {})[deg] = c
                rows.append([idx, axis, deg, light, name if img is not None else '', sharp, bright,
                             f'{time.time() - t0:.2f}'])
                print(f'\r{len(rows):3d}/{expected}  {axis} {deg:5.1f}', end='', flush=True)
                rotor.send('K')
            elif line.startswith(('DONE', 'ABORTED')):
                print(f'\n{line} in {time.time() - t0:.0f} s')
                break
            elif line:
                print('\nUNO:', line)
    except KeyboardInterrupt:
        rotor.send('!')
        print('\naborted')

    with open(os.path.join(out, 'frames.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['index', 'axis', 'ball_deg', 'light', 'file', 'sharpness', 'brightness', 't_s'])
        w.writerows(rows)

    if by_axis:
        contact_sheet([by_axis.get('X', []), by_axis.get('Y', [])], os.path.join(out, 'sheet_DOME.jpg'))

    if len(rows) != expected:
        print(f'WARNING: {len(rows)} frames, {expected} expected.')
    for axis, fl in sorted(first_last.items()):
        if 0.0 in fl and 360.0 in fl:
            s = similarity(fl[0.0], fl[360.0])
            verdict = 'ball came back to its start' if s > 0.9 else \
                      'CHECK: the ball may not have turned a full 360 (slip, or calibrate with C)'
            print(f'slip check {axis}: 0 vs 360 frame similarity {s:.2f} -> {verdict}')
    print(f'saved {len(rows)} frames and contact sheet to {out}')


def main():
    ap = argparse.ArgumentParser(description='ThangaBalls MUP capture')
    ap.add_argument('--port', default=None, help='Arduino serial port (found automatically if left out)')
    ap.add_argument('--webcam', type=int, default=None, help='use USB webcam N instead of the Pi camera')
    ap.add_argument('--no-camera', action='store_true', help='no camera: test the link to the UNO and the cycle only')
    ap.add_argument('--camera-index', type=int, default=0, help='which Pi camera (0 unless two are connected)')
    ap.add_argument('--test', action='store_true', help='take one test picture and report focus and brightness')
    ap.add_argument('--quick', action='store_true', help='kept for old commands; every cycle is now X360 -> Y360')
    ap.add_argument('--step', type=float, default=20.0, help='ball degrees between stops (default 20)')
    ap.add_argument('--crop', type=float, default=0.30, help='square crop side, fraction of the frame height (default 0.30)')
    ap.add_argument('--cx', type=float, default=0.5, help='crop centre across the frame, 0..1 (default 0.5)')
    ap.add_argument('--cy', type=float, default=0.5, help='crop centre down the frame, 0..1 (default 0.5)')
    ap.add_argument('--out', default='runs')
    args = ap.parse_args()

    if not 1 <= args.step <= 90:
        sys.exit('--step must be between 1 and 90 degrees')
    if abs(360 / args.step - round(360 / args.step)) > 1e-6:
        sys.exit(f'--step {args.step} does not divide 360; use 10, 15, 20, 30, 45, 60 or 90')

    if args.no_camera:
        cam = NoCamera()
    elif args.webcam is not None:
        cam = WebCam(args.webcam)
    else:
        try:
            cam = PiCamera(args.camera_index)
        except Exception as e:                              # noqa: BLE001
            sys.exit(f'Pi camera did not start: {e}\nClose rpicam-hello / open_camera.py and try again.')

    try:
        if args.test:
            run_test(cam, args)
            return
        rotor = Rotor(args.port or find_port())
        try:
            run_cycle(rotor, cam, args)
        finally:
            rotor.close()
    finally:
        cam.close()


if __name__ == '__main__':
    main()
