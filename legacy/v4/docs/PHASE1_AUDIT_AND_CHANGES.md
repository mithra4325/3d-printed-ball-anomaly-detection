# Phase 1 Audit & Change Log

## 1. Existing Workspace Findings

Workspace inspected: `/home/forge/Downloads/new fol`

| Item | Status / Details |
| --- | --- |
| `poc_spin_live.py` | Present (345 lines). Uses `Picamera2` + `H264Encoder`/`FfmpegOutput`, `pyserial` (115200 baud), `PIL`, `numpy`. Captures 1536×864 (`--zoom 3.0` on 4608×2592 IMX708 sensor), 120 stops (`X360 -> Y450 -> X360` at 10° step), writes `frames.csv`, `sheet.jpg`, `spin.mp4`, `stops.mp4`. |
| `mup_capture.py` | Present (298 lines). Earlier v2 capture script supporting `PiCam` (2304×1296 cropped to 388×388), `WebCam`, `NoCamera`, and `DF`/`DOME` lighting (`L1`/`L2`). |
| `MUP_Rotor.ino` | **Not found on disk** anywhere under `/home/forge`. Firmware is presumed flashed on the connected Arduino UNO (`/dev/ttyACM0`). Serial protocol was verified from `poc_spin_live.py`, `mup_capture.py`, and `/home/forge/Downloads/test_rotor.py`: 115200 baud, banner `"MUP rotor"`, commands `H`, `S<deg>`, `W0`/`W1`, `L0`/`L1`/`L2`, `U`, `D`, `X<deg>`, `Y<deg>`, `F`, `G`, `!`, responses `OK...`, `CAP <idx> <axis> <deg> [light]`, `DONE`, `ABORTED`, ack `K`. |
| `runs/` | 5 PoC capture directories from `2026-11-24` (`134535`, `142141`, `142604` at 388×388; `142728`, `143609` at 1536×864). Visual inspection showed colored marker markings on a test ball; therefore all existing runs remain **unlabeled** and are not assumed normal. |
| Anomalib source | Downloaded at `/home/forge/Downloads/anomalib-main` (`__version__ = "2.7.2.dev0"`). Not previously installed in system Python or any venv. |
| System Python | Python `3.13.5` (aarch64 Linux, Raspberry Pi 5, 4 GB RAM). Had `picamera2 0.3.39`, `pyserial 3.5`, `pillow 11.1.0`, `numpy 2.2.4`, `opencv 4.10.0`; no `torch`, `anomalib`, or `onnxruntime`. |

## 2. Existing Code Issues Identified Before Modifications

1. **Missing `MUP_Rotor.ino` source**: Cannot inspect or modify firmware locally unless the `.ino` file is copied onto the Pi.
2. **Ball framing in `poc_spin_live.py` (`1536x864`)**: With `--cx 0.5 --cy 0.5 --zoom 3.0`, the ball sits in the lower-center of the frame (`cx≈0.478, cy≈0.714`, radius `≈188 px`), while >70% of the frame shows stepper motor housings and rollers. Without an ROI crop, PaDiM wastes most of its spatial patches on background hardware.
3. **Unconditional `LensPosition` formatting (`poc_spin_live.py:203`)**: `md.get('LensPosition', 0):.2f` raises `TypeError` if `LensPosition` exists in metadata with value `None`.
4. **No serial `K` guarantee on error (`poc_spin_live.py:269-280`)**: Any exception during image capture or saving skipped `uno.send('K')`, leaving the UNO blocked waiting for `K`.
5. **Deferred `frames.csv` write**: `frames.csv` was written only after `DONE`/`ABORTED`, losing frame metadata if interrupted mid-cycle.
6. **`mup_capture.py` `K` without newline / tight metadata polling**: Sends `b'K'` without `\n` and polls `capture_metadata()` 4 times in a tight loop.
7. **System Python PEP 668**: System Python has apt-managed `picamera2`/`libcamera`; installing PyTorch/Anomalib globally would risk breaking hardware packages. Solved via `.venv` created with `--system-site-packages` and editable install of `/home/forge/Downloads/anomalib-main`.

## 3. Backups & File Changes

### Backups Created
- `backups/poc_spin_live.py.orig` — exact untouched copy of original `poc_spin_live.py`
- `backups/mup_capture.py.orig` — exact untouched copy of original `mup_capture.py`

### Modified Existing Files
- `poc_spin_live.py`:
  - Fixed `LensPosition` `None` formatting guard in `focus_and_lock()`.
  - Wrapped `CAP` handling in `try ... except ... finally: uno.send('K')` so the Arduino handshake never stalls even if capture or inference fails.
  - Moved `frames.csv` writing into `finally:` so partial runs still preserve frame logs.
  - Added opt-in `--inspect`, `--model-dir`, `--backend`, `--min-anomalous-frames`, `--severe-factor`, and `--ball-id` CLI flags. Running without `--inspect` preserves original capture behavior.

- `mup_capture.py`:
  - Updated live progress and final summary output to display capture throughput in frames per second (`frames/s`) and frames per minute (`frames/min`). (Original preserved at `backups/mup_capture.py.orig`.)
- `runs/*` — all 5 existing PoC runs untouched.
