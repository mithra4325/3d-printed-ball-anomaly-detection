#!/usr/bin/env python3
"""Train PaDiM + ResNet18 anomaly detection model(s) using Anomalib.

Supports:
  - mode='global': Single PaDiM model trained on all rotational positions.
  - mode='axis' / 'pass' / 'sector': Separate view-grouped PaDiM models to
    investigate and mitigate rotation-related variability.
  - mode='both': Trains both 'global' and 'axis' models for direct comparison.
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from anomalib.data import Folder
from anomalib.data.utils import TestSplitMode, ValSplitMode
from anomalib.engine import Engine
from anomalib.models import Padim
from anomalib.pre_processing import PreProcessor
from torchvision.transforms.v2 import Compose, Normalize, Resize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.session_utils import utc_now_iso, view_group_for_frame  # noqa: E402
from training.common import (  # noqa: E402
    DATASET_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODELS_DIR,
    RESULTS_DIR,
    load_dataset_manifest,
    load_splits_csv,
    save_json,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("thangaballs.train")


def build_padim_model(
    image_size: int = 224,
    backbone: str = "resnet18",
    layers: list[str] | None = None,
    pre_trained: bool = True,
    n_features: int = 100,
) -> Padim:
    """Initialize Anomalib Padim with ResNet18 and explicit Resize + ImageNet Normalize."""
    layers = layers or ["layer1", "layer2", "layer3"]
    pre_processor = PreProcessor(
        transform=Compose([
            Resize((image_size, image_size), antialias=True),
            Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
    )
    # Disable built-in PostProcessor so raw Mahalanobis scores are preserved and
    # threshold calibration happens cleanly on validation data without hardcoded 0.5.
    return Padim(
        backbone=backbone,
        layers=layers,
        pre_trained=pre_trained,
        n_features=n_features,
        pre_processor=pre_processor,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _prepare_group_folder(
    group_root: Path,
    train_rows: list[dict[str, str]],
    dataset_dir: Path,
) -> Path:
    """Create a lightweight symlink folder containing train/good for one view group."""
    train_dir = group_root / "train" / "good"
    if train_dir.exists():
        shutil.rmtree(train_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    for row in train_rows:
        src = dataset_dir / row["prepared_path"]
        if src.exists():
            _link_or_copy(src, train_dir / src.name)
    return train_dir


def _score_normal_images(model: Padim, image_paths: list[Path]) -> list[float]:
    """Run trained PyTorch PaDiM model over normal images to measure baseline score distribution."""
    from PIL import Image
    from torchvision.transforms.v2.functional import to_dtype, to_image

    model.eval()
    scores: list[float] = []
    with torch.no_grad():
        for p in image_paths:
            with Image.open(p) as im:
                tensor = to_dtype(to_image(im.convert("RGB")), torch.float32, scale=True).unsqueeze(0)
            out = model(tensor)
            scores.append(float(out.pred_score.squeeze().item()))
    return scores


def _export_hybrid_onnx(model: Padim, out_model_dir: Path, image_size: int) -> tuple[Path, Path]:
    """Export ResNet18+embedding extractor to single-file ONNX and save PaDiM stats as .npz.

    Anomalib 2.7.2's full-model dynamo ONNX exporter attempts to trace and constant-fold
    the ~125 MB inverse covariance tensor, which can exhaust 4 GB RAM on Raspberry Pi 5.
    Exporting the lightweight (~11 MB) backbone+embedding graph to ONNX and storing
    (mean, inv_covariance) in padim_stats.npz avoids OOM while remaining numerically identical.
    """
    import onnx

    class _BackboneEmbedder(torch.nn.Module):
        def __init__(self, padim_module: Padim) -> None:
            super().__init__()
            self.pre = padim_module.pre_processor
            self.fe = padim_module.model.feature_extractor
            self.layers = padim_module.model.layers
            self.register_buffer("idx", padim_module.model.idx.clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.pre is not None:
                x = self.pre(x)
            feats = self.fe(x)
            emb = feats[self.layers[0]]
            for layer_name in self.layers[1:]:
                le = torch.nn.functional.interpolate(feats[layer_name], size=emb.shape[-2:], mode="nearest")
                emb = torch.cat((emb, le), dim=1)
            return torch.index_select(emb, 1, self.idx)

    embedder = _BackboneEmbedder(model).eval()
    probe = torch.zeros(1, 3, image_size, image_size)
    raw_onnx = out_model_dir / "_backbone_raw.onnx"
    final_onnx = out_model_dir / "backbone.onnx"
    torch.onnx.export(
        embedder,
        (probe,),
        str(raw_onnx),
        input_names=["input"],
        output_names=["embedding"],
        opset_version=18,
        dynamo=True,
    )
    onnx_model = onnx.load(str(raw_onnx), load_external_data=True)
    onnx.save_model(onnx_model, str(final_onnx), save_as_external_data=False)
    for leftover in (raw_onnx, out_model_dir / "_backbone_raw.onnx.data"):
        if leftover.exists():
            leftover.unlink()

    stats_path = out_model_dir / "padim_stats.npz"
    np.savez(
        stats_path,
        mean=model.model.gaussian.mean.detach().cpu().numpy().astype(np.float32),
        inv_covariance=model.model.gaussian.inv_covariance.detach().cpu().numpy().astype(np.float32),
    )
    return final_onnx, stats_path


def train_single_group(
    group_name: str,
    train_dir: Path,
    out_model_dir: Path,
    log_root: Path,
    image_size: int,
    backbone: str,
    layers: list[str],
    pre_trained: bool,
    n_features: int,
    batch_size: int,
    num_workers: int,
    onnx_mode: str,
    export_torch: bool,
) -> dict[str, Any]:
    """Fit one PaDiM model on normal images and export .ckpt, .pt, and .onnx."""
    image_paths = sorted(
        p for p in train_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not image_paths:
        raise RuntimeError(f"No training images found in {train_dir} for group '{group_name}'")

    logger.info("Training group '%s': %d normal images, image_size=%dx%d", group_name, len(image_paths), image_size, image_size)
    t0 = time.perf_counter()

    datamodule = Folder(
        name=f"thangaballs_{group_name}",
        normal_dir=train_dir,
        train_batch_size=batch_size,
        eval_batch_size=batch_size,
        num_workers=num_workers,
        test_split_mode=TestSplitMode.NONE,
        val_split_mode=ValSplitMode.NONE,
    )
    model = build_padim_model(
        image_size=image_size,
        backbone=backbone,
        layers=layers,
        pre_trained=pre_trained,
        n_features=n_features,
    )

    engine = Engine(
        default_root_dir=log_root,
        accelerator="cpu",
        devices=1,
        limit_val_batches=0,
        enable_progress_bar=False,
    )
    engine.fit(model=model, datamodule=datamodule)
    fit_seconds = time.perf_counter() - t0

    out_model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dest = out_model_dir / "model.ckpt"
    if engine.best_model_path and Path(engine.best_model_path).exists():
        shutil.copy2(engine.best_model_path, ckpt_dest)
    else:
        engine.trainer.save_checkpoint(ckpt_dest)

    pt_path = None
    if export_torch:
        exported_pt = model.to_torch(export_root=out_model_dir / "exports", model_file_name="model")
        pt_dest = out_model_dir / "model.pt"
        shutil.copy2(exported_pt, pt_dest)
        pt_path = str(pt_dest)

    onnx_path = None
    backbone_onnx_path = None
    stats_path = None
    if onnx_mode == "hybrid":
        b_onnx, s_npz = _export_hybrid_onnx(model, out_model_dir, image_size)
        backbone_onnx_path = str(b_onnx)
        stats_path = str(s_npz)
    elif onnx_mode == "full":
        exported_onnx = model.to_onnx(
            export_root=out_model_dir / "exports",
            model_file_name="model",
            input_size=(image_size, image_size),
        )
        onnx_dest = out_model_dir / "model.onnx"
        shutil.copy2(exported_onnx, onnx_dest)
        onnx_path = str(onnx_dest)

    train_scores = _score_normal_images(model, image_paths[: min(len(image_paths), 240)])
    arr = np.asarray(train_scores, dtype=np.float64)

    del model, engine, datamodule
    gc.collect()
    normal_stats = {
        "n_scored": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
        "provisional_threshold_p99_or_3sigma": float(max(np.percentile(arr, 99), arr.mean() + 3.0 * arr.std())),
    }

    return {
        "group": group_name,
        "train_image_count": len(image_paths),
        "fit_seconds": round(fit_seconds, 2),
        "ckpt_path": str(ckpt_dest),
        "pt_path": pt_path,
        "onnx_path": onnx_path,
        "backbone_onnx_path": backbone_onnx_path,
        "stats_path": stats_path,
        "train_score_stats": normal_stats,
    }


def train_pipeline(args: argparse.Namespace) -> list[Path]:
    """Run PaDiM + ResNet18 training according to selected grouping mode."""
    dataset_dir = Path(args.dataset_dir)
    manifest = load_dataset_manifest(dataset_dir)
    rows = load_splits_csv(dataset_dir)
    train_rows = [r for r in rows if r["split"] == "train_good"]
    if not train_rows:
        raise RuntimeError("No 'train_good' rows found in dataset/splits.csv. Prepare labeled normal balls first.")

    modes = ["global", "axis"] if args.mode == "both" else [args.mode]
    trained_dirs: list[Path] = []
    layers = [s.strip() for s in args.layers.split(",") if s.strip()]

    for mode in modes:
        tag = f"padim_resnet18_{mode}" if args.tag is None else (f"{args.tag}_{mode}" if len(modes) > 1 else args.tag)
        model_root = Path(args.models_dir) / tag
        log_root = Path(args.results_dir) / "training_logs" / tag
        model_root.mkdir(parents=True, exist_ok=True)
        log_root.mkdir(parents=True, exist_ok=True)

        grouped_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in train_rows:
            g = view_group_for_frame(
                axis=row["axis"],
                ball_deg=float(row["ball_deg"]),
                index=int(row["frame_index"]),
                mode=mode,
            )
            grouped_rows[g].append(row)

        group_results: dict[str, Any] = {}
        staging_root = model_root / "_staging"
        for group_name, g_rows in sorted(grouped_rows.items()):
            train_dir = _prepare_group_folder(staging_root / group_name, g_rows, dataset_dir)
            res = train_single_group(
                group_name=group_name,
                train_dir=train_dir,
                out_model_dir=model_root / ("weights" if mode == "global" else f"groups/{group_name}"),
                log_root=log_root / group_name,
                image_size=args.image_size,
                backbone=args.backbone,
                layers=layers,
                pre_trained=not args.no_pretrained,
                n_features=args.n_features,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                onnx_mode="none" if args.no_onnx else args.onnx_mode,
                export_torch=not args.no_torch,
            )
            group_results[group_name] = res

        if staging_root.exists():
            shutil.rmtree(staging_root)

        # Build threshold defaults (provisional until evaluate.py calibrates on validation set)
        thresholds_by_group = {
            g: info["train_score_stats"]["provisional_threshold_p99_or_3sigma"]
            for g, info in group_results.items()
        }

        training_config = {
            "created_at": utc_now_iso(),
            "model": "Padim",
            "backbone": args.backbone,
            "pre_trained": not args.no_pretrained,
            "layers": layers,
            "n_features": args.n_features,
            "image_size": [args.image_size, args.image_size],
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "view_mode": mode,
            "roi": manifest.get("roi", {"enabled": False}),
        }
        dataset_stats = {
            "train_normal_balls": manifest["balls"]["train_normal"],
            "test_normal_balls": manifest["balls"]["test_normal"],
            "test_defect_balls": manifest["balls"]["test_defect"],
            "counts": manifest["counts"],
            "train_images_per_group": {g: info["train_image_count"] for g, info in group_results.items()},
        }
        model_manifest = {
            "tag": tag,
            "created_at": training_config["created_at"],
            "model": "Padim",
            "backbone": args.backbone,
            "layers": layers,
            "n_features": args.n_features,
            "image_size": [args.image_size, args.image_size],
            "view_mode": mode,
            "roi": training_config["roi"],
            "groups": group_results,
            "threshold_status": "provisional_train_normal_only",
            "thresholds": thresholds_by_group,
        }

        save_json(model_root / "training_config.json", training_config)
        save_json(model_root / "dataset_stats.json", dataset_stats)
        save_json(model_root / "model_manifest.json", model_manifest)
        save_json(log_root / "training_summary.json", {"config": training_config, "dataset": dataset_stats, "groups": group_results})

        logger.info("Saved trained model bundle to %s", model_root)
        trained_dirs.append(model_root)

    return trained_dirs


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Anomalib PaDiM + ResNet18 for ThangaBalls")
    ap.add_argument("--dataset-dir", default=str(DATASET_DIR))
    ap.add_argument("--models-dir", default=str(MODELS_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--tag", default=None, help="Optional model output subfolder name")
    ap.add_argument(
        "--mode",
        choices=("global", "axis", "pass", "sector", "both"),
        default="both",
        help="View grouping mode ('both' trains global and axis models for Phase 8 comparison)",
    )
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--layers", default="layer1,layer2,layer3")
    ap.add_argument("--n-features", type=int, default=100)
    ap.add_argument("--image-size", type=int, default=224, help="Input resolution H=W (default 224 for Pi 5 speed/RAM)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument(
        "--onnx-mode",
        choices=("hybrid", "full", "none"),
        default="hybrid",
        help="'hybrid' (default, Pi-safe) exports backbone.onnx + padim_stats.npz; 'full' uses Anomalib to_onnx",
    )
    ap.add_argument("--no-onnx", action="store_true")
    ap.add_argument("--no-torch", action="store_true")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    train_pipeline(args)


if __name__ == "__main__":
    main()
