# Dashboard

Live operator & engineering inspection GUI (PyQt5) and CLI entrypoint for the Raspberry Pi 5 + Arducam IMX708 + Arduino UNO rotor rig.

## Files

| File | Purpose |
|---|---|
| `poc_spin_live.py` | Main CLI & GUI launcher (`--calibrate`, `--flicker-test`, `--test`, `--scan`, or live PyQt5 dashboard) |
| `inspection_gui.py` | Live PyQt5 dashboard (`Live Inspection` & `Frames / Setup` tabs, Scan Modes including **Fast scan**, **Stop-and-shoot**, and **Max precision**, live inspecting timer & frame counter, **View Stats**, and global **Stop** control) |

## Usage

Run from the repository root:

```bash
# Launch live dashboard
python3 dashboard/poc_spin_live.py

# First-time calibration / diagnostics
python3 dashboard/poc_spin_live.py --calibrate
python3 dashboard/poc_spin_live.py --flicker-test
python3 dashboard/poc_spin_live.py --test

# Offline simulation using recorded images (no rotor required)
python3 dashboard/poc_spin_live.py --sim-camera model/data/prepared/good --no-rotor
```
