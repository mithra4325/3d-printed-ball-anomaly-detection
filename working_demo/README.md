# Working Demo

Live screen-recorded demonstrations of all three scan modes running on the Raspberry Pi 5 + Arducam IMX708 + Arduino UNO rig (`model/radial_padim_v5`), plus upload folders for additional media.

## Recorded Scan Mode Videos (`videos/`)

Each recording captures: selecting the scan mode in **Frames / Setup**, running the live **Inspect Ball** capture (`INSPECTING` banner with live **Frames captured** & **Timer**), showing the final verdict & worst-frame heatmap on **Live Inspection**, and opening **Frames / Setup** with **View Stats**, frame classification (`OK`/`DEFECT` + suspected defect type), and side-by-side full-ball heatmap overlays.

| Video | Mode | Result Summary | Duration / Size |
|---|---|---|---|
| `videos/01_fast_scan_demo.mp4` | **Fast scan (~6 s)** | `38/38` frames · `capture 5.79 s`, `total 17.0 s` · `REWORK` (`1.37×`, `14/38` flagged, `suspected dent / flat / other`) | `32.4 s` / `471 KB` |
| `videos/02_stop_and_shoot_demo.mp4` | **Stop-and-shoot (sharpest)** | `38/38` frames · `capture 19.73 s`, `total 29.7 s` · `REWORK` (`1.54×`, `17/38` flagged, `suspected dent / flat / other`) | `45.0 s` / `745 KB` |
| `videos/03_max_precision_demo.mp4` | **Max precision (per-frame calibrate & light)** | `38/38` frames · per-frame crop/focus/gain locked within 5 s cap (`total 184.0 s` actual scan; middle wait trimmed for demo) · `REWORK` (`1.64×`, `17/38` flagged) | `59.4 s` / `1.1 MB` |

## Additional Uploads
- `photos/` — rig setup photos, inspected ball photos, defect close-ups, or UI screenshots
- `videos/` — additional demo videos
