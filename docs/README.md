# ThangaBalls v5 Documentation Media

Screenshots and recordings captured from the live Raspberry Pi 5 + Arducam IMX708 + Arduino MUP Rotor v4 inspection system on `2026-12-01`.

## Videos

| File | Description | Specs |
|---|---|---|
| `dashboard_live_demo.mp4` | Live screen recording of the PyQt5 dashboard performing a full 360° X + 360° Y inspection on the rig (idle → scanning → `REWORK` verdict + heatmap) | 1320×820 H.264, 10 fps, 19.4 s |
| `rig_spin_raw.mp4` | Raw calibrated Pi camera (`imx708`) video feed during the 360° X + Y ball spin | 464×464 H.264, ~14.35 fps, 6.1 s |

## Live Dashboard Screenshots

| File | Description |
|---|---|
| `01_dashboard_ready.png` | **Live Inspection** tab ready state (`Camera`, `Rotor`, `Model: radial_padim_v5` green; calibrated target overlay and telemetry) |
| `02_dashboard_inspecting.png` | Mid-scan state during live 360° capture (`INSPECTING` badge, live progress status, Stop button enabled) |
| `03_dashboard_rework_result.png` | Completed live inspection showing **`REWORK`** verdict (`1.64×` threshold, `17 / 38` frames flagged), worst-frame heatmap overlay, batch counters, and history table |
| `04_dashboard_frames_breakdown.png` | **Frames / Setup** tab showing per-frame scores (`Y 300°` worst frame selected) with side-by-side original crop & anomaly heatmap, plus setup controls (`Calibrate Framing`, `Re-lock Focus & Exposure`, `Flicker Test`, `Open Last Run Folder`) |
| `05_dashboard_ok_example.png` | **Live Inspection** tab showing an **`OK`** verdict (`0.78×` threshold, `0 / 38` frames flagged) |

## Calibration, Scan & Model Evaluation Visuals

| File | Description |
|---|---|
| `calibration_wide.jpg` | Wide-view calibration detection (`config/calibration_wide.jpg`) |
| `calibration_check.jpg` | Calibrated framing verification (`76%` ball fill, `1.5%` centre offset) |
| `scan_worst_overlay.jpg` | Worst-frame anomaly heatmap overlay from the recorded live rig scan |
| `scan_contact_sheet.jpg` | 38-frame contact sheet (`X` row top, `Y` row bottom, every `20°`) from the live rig scan |
| `dataset_sheet.jpg` | Contact sheet of prepared good and defect training crops (`data/prepared/`) |
| `eval_score_histogram.png` | Leave-one-out good vs defect anomaly score distribution (AUROC `0.938`) |
| `eval_defect_heatmaps.jpg` | Anomaly heatmaps across the 11 defect test images |
| `eval_good_heatmaps.jpg` | Held-out anomaly heatmaps across the 19 good images |
