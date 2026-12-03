# Model (`radial_padim_v5`)

Everything related to the anomaly detection model — dataset preparation, training, evaluation, inference code, weights, and ONNX feature extractor — is organized inside this folder.

## Folder Structure

| Folder | Contents |
|---|---|
| `thangaball/` | Core inference & preprocessing library (`ballprep.py`, `features.py`, `radial_padim.py`, `detector.py`, `config.py`) |
| `training/` | Dataset & training pipeline (`prepare_dataset.py`, `train.py`, `evaluate.py`, `set_threshold.py`) |
| `tools/` | Utilities: ONNX ResNet18 exporter (`export_backbone.py`) and Pi speed benchmark (`benchmark.py`) |
| `backbone/` | ImageNet ResNet18 (`layer1`–`layer3`, 100 channels) exported to ONNX (`resnet18_l123_f100.onnx` + `.json`) |
| `radial_padim_v5/` | Shipped model weights (`padim_stats.npz`), `model_manifest.json`, and `heldout_good_scores.csv` |
| `data/` | Dataset index (`index.csv`), quality report (`data_quality.csv`), and prepared 336×336 wide crops (`prepared/good/`, `prepared/defect/`) |
| `evaluation/` | Evaluation metrics (`EVALUATION.md`, `REPORT_v5.md`, `evaluation_summary.json`, `scores.csv`) and visual plots (`hist.png`, heatmaps, `dataset_sheet.jpg`) |

## Quick Commands

Run from the repository root:

```bash
# Prepare crops from good & defect scans
python3 model/training/prepare_dataset.py --good runs/<good_scan> ... --defect runs/<defect_scan> ...

# Train radial PaDiM from scratch (leave-one-group-out threshold)
python3 model/training/train.py --sectors 4 --source-note "rig, Arducam IMX708"

# Evaluate and regenerate reports in model/evaluation/
python3 model/training/evaluate.py

# Adjust decision threshold manually
python3 model/training/set_threshold.py 24.5 --why "higher defect sensitivity"

# Benchmark inference speed
python3 model/tools/benchmark.py
```
