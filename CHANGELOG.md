# Changelog

## v5.0.0 · 30 Nov 2026

Rebuilt the inspection software. The v4 files are kept for reference in `legacy/v4/` and are not
used. See `reports/REPORT_v5.md`.

### Added
- `thangaball/` library: ball finding and centred crop, colour normalisation, radial PaDiM, detector
  with the ball decision rule and a suspected defect type.
- `models/backbone/resnet18_l123_f100.onnx`: ResNet18 layer1–3 feature extractor (timm
  `resnet18.a1_in1k` ImageNet weights) with normalisation and channel selection inside the graph.
  The Pi needs neither torch nor Anomalib.
- `models/radial_padim_v5/`: trained from scratch on the `Good ball` photos, with a leave-one-out threshold.
- `training/prepare_dataset.py`: non-recursive good / defect folders, quality checks,
  `data_quality.csv`, dataset contact sheet, rig-scan grouping and camera settings.
- `training/train.py`, `training/evaluate.py`, `training/set_threshold.py`.
- `poc_spin_live.py --calibrate | --flicker-test | --test | --scan [--inspect]`.
- `capture/rig.py`: focus sweep and exposure measured on the ball, then locked; camera settings
  written to `frames.csv` and `metadata.json`.
- Dashboard: Operator and Engineering tabs, per-ball traceability CSV per batch, export, deletion of
  OK-ball pictures (optional), status light for camera settings vs model.
- `tools/benchmark.py`, `tests/test_smoke.py`, `setup_pi.sh`, `requirements-pi.txt`,
  `requirements-dev.txt`.

### Removed
- All previously trained models, thresholds, results, dataset splits and run logs.
- Anomalib / PyTorch at run time; the continuous live-frame inference; the legacy non-v4 camera path.

### Changed
- Threshold now comes from held-out good scores, not training scores.
- Only the ball is scored (inner 80 % of the radius); backgrounds and rollers are ignored.
