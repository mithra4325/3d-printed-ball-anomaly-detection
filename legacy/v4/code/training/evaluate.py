#!/usr/bin/env python3
"""Evaluate trained PaDiM + ResNet18 model(s) on held-out normal and defective balls.

Computes:
  - Validation-calibrated anomaly threshold (never hardcoded 0.5)
  - Image-level AUROC, Precision, Recall, F1-score, Confusion Matrix, FPR
  - Pixel-level AUROC when ground-truth defect masks are available
  - Per-axis and per-angle false-positive breakdown (Phase 8 rotation variability)
  - Side-by-side comparison if multiple models (e.g. global vs axis) are evaluated
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.session_utils import utc_now_iso, view_group_for_frame  # noqa: E402
from inference.anomaly_detector import PadimAnomalyDetector  # noqa: E402
from training.common import (  # noqa: E402
    DATASET_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    load_dataset_manifest,
    load_model_manifest,
    load_splits_csv,
    save_json,
)


def calibrate_threshold_from_validation(
    scores: np.ndarray,
    labels: np.ndarray,
    ball_ids: list[str],
    normal_quantile: float = 0.99,
) -> tuple[dict[str, float], str, list[int]]:
    """Calibrate anomaly threshold on validation data without hardcoding 0.5.

    When multiple normal & defective balls exist, reserves one ball of each class
    (or half the balls) for validation threshold selection and evaluates on the
    remaining test balls. If only 1 ball per class exists, uses all available
    test samples for threshold search and warns about single-ball optimism.
    If defective samples are absent, calibrates solely on normal percentile + 3-sigma.
    """
    unique_pos_balls = sorted({b for b, y in zip(ball_ids, labels) if y == 1})
    unique_neg_balls = sorted({b for b, y in zip(ball_ids, labels) if y == 0})

    if len(unique_pos_balls) == 0:
        neg_scores = scores[labels == 0]
        if len(neg_scores) == 0:
            raise RuntimeError("No test samples available for threshold calibration.")
        thresh = float(max(np.quantile(neg_scores, normal_quantile), neg_scores.mean() + 3.0 * neg_scores.std()))
        eval_indices = list(range(len(scores)))
        return {"global": thresh}, "normal_only_percentile_3sigma", eval_indices

    # Choose validation subset by physical ball ID when possible
    if len(unique_neg_balls) >= 2 and len(unique_pos_balls) >= 2:
        val_balls = set(unique_neg_balls[: max(1, len(unique_neg_balls) // 2)]) | set(
            unique_pos_balls[: max(1, len(unique_pos_balls) // 2)]
        )
        val_mask = np.array([b in val_balls for b in ball_ids], dtype=bool)
        eval_indices = [i for i, m in enumerate(val_mask) if not m]
        method = "validation_balls_f1_optimal"
    else:
        val_mask = np.ones(len(scores), dtype=bool)
        eval_indices = list(range(len(scores)))
        method = "in_sample_f1_optimal_insufficient_balls_warning"

    v_scores = scores[val_mask]
    v_labels = labels[val_mask]

    best_thresh = float(np.median(v_scores))
    best_f1 = -1.0
    candidates = np.unique(np.quantile(v_scores, np.linspace(0.01, 0.99, 99)))
    for cand in candidates:
        preds = (v_scores >= cand).astype(int)
        f1 = f1_score(v_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_thresh = float(cand)

    return {"global": best_thresh}, method, eval_indices


def _save_plots(
    out_dir: Path,
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    cm: list[list[int]] | None,
    axis_fp: dict[str, dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Score distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    neg = scores[labels == 0]
    pos = scores[labels == 1]
    if len(neg):
        ax.hist(neg, bins=25, alpha=0.65, label=f"Normal (n={len(neg)})", color="#2a9d8f")
    if len(pos):
        ax.hist(pos, bins=25, alpha=0.65, label=f"Defective (n={len(pos)})", color="#e76f51")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label=f"Threshold = {threshold:.4f}")
    ax.set_title("PaDiM Anomaly Score Distribution")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Frame Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "score_distribution.png", dpi=150)
    plt.close(fig)

    # 2. ROC curve (only if both classes exist)
    if len(neg) > 0 and len(pos) > 0:
        fpr, tpr, _ = roc_curve(labels, scores)
        auroc = roc_auc_score(labels, scores)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(fpr, tpr, label=f"AUROC = {auroc:.4f}", color="#264653", linewidth=2)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Image-Level ROC Curve")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / "roc_curve.png", dpi=150)
        plt.close(fig)

    # 3. Confusion matrix
    if cm is not None:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        arr = np.asarray(cm)
        im = ax.imshow(arr, cmap="Blues")
        ax.set_xticks([0, 1], ["Pred Normal", "Pred Defect"])
        ax.set_yticks([0, 1], ["True Normal", "True Defect"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black", fontsize=12)
        ax.set_title("Confusion Matrix")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
        plt.close(fig)

    # 4. Per-axis false positive rate
    if axis_fp:
        axes_names = sorted(axis_fp.keys())
        fprs = [axis_fp[k]["fpr"] for k in axes_names]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(axes_names, fprs, color="#457b9d")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("False Positive Rate")
        ax.set_title("Normal-Ball False Positive Rate by Rotation Axis")
        fig.tight_layout()
        fig.savefig(out_dir / "axis_false_positive_rate.png", dpi=150)
        plt.close(fig)


def evaluate_model(
    model_dir: Path,
    dataset_dir: Path = DATASET_DIR,
    results_dir: Path = RESULTS_DIR,
    backend: str = "auto",
    update_manifest_thresholds: bool = True,
) -> dict[str, Any]:
    """Evaluate a trained model bundle on test/good and test/defect."""
    manifest = load_dataset_manifest(dataset_dir)
    model_manifest = load_model_manifest(model_dir)
    rows = load_splits_csv(dataset_dir)
    test_rows = [r for r in rows if r["split"] in ("test_good", "test_defect")]

    if not test_rows:
        report = {
            "evaluated_at": utc_now_iso(),
            "model_tag": model_manifest["tag"],
            "view_mode": model_manifest["view_mode"],
            "status": "no_test_data",
            "message": (
                "No separate test images found in dataset/test/good or dataset/test/defect. "
                "Meaningful defect-detection performance has not yet been established."
            ),
        }
        out_dir = results_dir / f"eval_{model_manifest['tag']}"
        save_json(out_dir / "evaluation_report.json", report)
        print(report["message"])
        return report

    detector = PadimAnomalyDetector(model_dir=model_dir, backend=backend, apply_roi_on_input=False)
    view_mode = model_manifest["view_mode"]

    scores: list[float] = []
    labels: list[int] = []
    ball_ids: list[str] = []
    axes: list[str] = []
    degs: list[float] = []
    groups_used: list[str] = []
    pixel_scores: list[np.ndarray] = []
    pixel_gts: list[np.ndarray] = []

    pred_rows: list[dict[str, Any]] = []
    for row in test_rows:
        img_path = dataset_dir / row["prepared_path"]
        y_true = 1 if row["split"] == "test_defect" else 0
        group_key = view_group_for_frame(
            axis=row["axis"],
            ball_deg=float(row["ball_deg"]),
            index=int(row["frame_index"]),
            mode=view_mode,
        )
        res = detector.predict_image(img_path, group_key=group_key)
        scores.append(res.score)
        labels.append(y_true)
        ball_ids.append(row["ball_id"])
        axes.append(row["axis"])
        degs.append(float(row["ball_deg"]))
        groups_used.append(res.group_used)

        if y_true == 1 and row.get("mask_path"):
            m_path = dataset_dir / row["mask_path"]
            if m_path.exists():
                with Image.open(m_path) as m_im:
                    m_resized = m_im.convert("L").resize(
                        (res.anomaly_map.shape[1], res.anomaly_map.shape[0]),
                        Image.Resampling.NEAREST,
                    )
                    gt_bin = (np.asarray(m_resized) > 127).astype(np.uint8)
                pixel_scores.append(res.anomaly_map.astype(np.float32).ravel())
                pixel_gts.append(gt_bin.ravel())

        pred_rows.append(
            {
                "prepared_path": row["prepared_path"],
                "ball_id": row["ball_id"],
                "axis": row["axis"],
                "ball_deg": row["ball_deg"],
                "group": res.group_used,
                "y_true": y_true,
                "score": round(res.score, 6),
                "latency_ms": round(res.latency_ms, 2),
            }
        )

    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=int)

    # Per-group calibration when view_mode != 'global', else global calibration
    thresholds_by_group: dict[str, float] = {}
    if view_mode == "global":
        thresh_map, calib_method, eval_indices = calibrate_threshold_from_validation(
            scores_arr, labels_arr, ball_ids
        )
        thresholds_by_group["all"] = thresh_map["global"]
    else:
        # Calibrate per view group using group samples; fallback to global threshold
        global_t_map, calib_method, eval_indices = calibrate_threshold_from_validation(
            scores_arr, labels_arr, ball_ids
        )
        for g_name in sorted(set(groups_used)):
            idx_g = [i for i, g in enumerate(groups_used) if g == g_name]
            g_scores = scores_arr[idx_g]
            g_labels = labels_arr[idx_g]
            g_balls = [ball_ids[i] for i in idx_g]
            if len(np.unique(g_labels)) == 2:
                gt_map, _, _ = calibrate_threshold_from_validation(g_scores, g_labels, g_balls)
                thresholds_by_group[g_name] = gt_map["global"]
            elif np.any(g_labels == 0):
                neg_g = g_scores[g_labels == 0]
                thresholds_by_group[g_name] = float(max(np.quantile(neg_g, 0.99), neg_g.mean() + 3.0 * neg_g.std()))
            else:
                thresholds_by_group[g_name] = global_t_map["global"]

    # Evaluate predictions on eval_indices using calibrated thresholds
    eval_scores = scores_arr[eval_indices]
    eval_labels = labels_arr[eval_indices]
    eval_preds = np.array(
        [1 if scores_arr[i] >= thresholds_by_group[groups_used[i]] else 0 for i in eval_indices],
        dtype=int,
    )

    for i, r in enumerate(pred_rows):
        t = thresholds_by_group[r["group"]]
        r["threshold"] = round(t, 6)
        r["y_pred"] = int(r["score"] >= t)

    n_pos = int(np.sum(eval_labels == 1))
    n_neg = int(np.sum(eval_labels == 0))
    n_defect_balls = len(manifest["balls"]["test_defect"])

    insufficient_defects = n_pos == 0 or n_defect_balls < 2
    metrics: dict[str, Any] = {
        "n_eval_images": int(len(eval_indices)),
        "n_normal_images": n_neg,
        "n_defect_images": n_pos,
        "n_test_normal_balls": len(manifest["balls"]["test_normal"]),
        "n_test_defect_balls": n_defect_balls,
    }

    cm_list: list[list[int]] | None = None
    if n_neg > 0 and n_pos > 0:
        cm = confusion_matrix(eval_labels, eval_preds, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        cm_list = cm.tolist()
        metrics.update(
            {
                "image_auroc": float(roc_auc_score(eval_labels, eval_scores)),
                "accuracy": float((tp + tn) / max(tp + tn + fp + fn, 1)),
                "precision": float(precision_score(eval_labels, eval_preds, zero_division=0)),
                "recall": float(recall_score(eval_labels, eval_preds, zero_division=0)),
                "f1_score": float(f1_score(eval_labels, eval_preds, zero_division=0)),
                "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
                "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            }
        )
    elif n_neg > 0:
        fp = int(np.sum(eval_preds == 1))
        tn = int(np.sum(eval_preds == 0))
        cm_list = [[tn, fp], [0, 0]]
        metrics.update(
            {
                "image_auroc": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": 0, "tp": 0},
            }
        )

    if pixel_scores and pixel_gts:
        all_px_s = np.concatenate(pixel_scores)
        all_px_y = np.concatenate(pixel_gts)
        if len(np.unique(all_px_y)) == 2:
            metrics["pixel_auroc"] = float(roc_auc_score(all_px_y, all_px_s))
        else:
            metrics["pixel_auroc"] = None
    else:
        metrics["pixel_auroc"] = None

    # Phase 8: per-axis false positive breakdown on normal test frames
    axis_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"normal_total": 0, "false_positives": 0, "scores": []})
    for idx in eval_indices:
        if labels_arr[idx] == 0:
            ax_name = axes[idx]
            axis_stats[ax_name]["normal_total"] += 1
            axis_stats[ax_name]["scores"].append(float(scores_arr[idx]))
            if scores_arr[idx] >= thresholds_by_group[groups_used[idx]]:
                axis_stats[ax_name]["false_positives"] += 1

    axis_fp_summary = {}
    for ax_name, st in sorted(axis_stats.items()):
        tot = st["normal_total"]
        fps = st["false_positives"]
        arr_s = np.asarray(st["scores"], dtype=np.float64)
        axis_fp_summary[ax_name] = {
            "normal_total": tot,
            "false_positives": fps,
            "fpr": float(fps / tot) if tot > 0 else 0.0,
            "score_mean": float(arr_s.mean()) if tot > 0 else 0.0,
            "score_std": float(arr_s.std()) if tot > 0 else 0.0,
        }

    status_msg = (
        "WARNING: Insufficient defective balls/images for statistically meaningful defect-detection evaluation."
        if insufficient_defects
        else "Evaluation complete on separate normal and defective balls."
    )

    report = {
        "evaluated_at": utc_now_iso(),
        "model_tag": model_manifest["tag"],
        "view_mode": view_mode,
        "backend": detector.backend_name,
        "threshold_calibration_method": calib_method,
        "calibrated_thresholds": thresholds_by_group,
        "sufficient_defect_data": not insufficient_defects,
        "status_message": status_msg,
        "metrics": metrics,
        "rotation_axis_false_positives": axis_fp_summary,
    }

    out_dir = results_dir / f"eval_{model_manifest['tag']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "evaluation_report.json", report)

    with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["prepared_path", "ball_id", "axis", "ball_deg", "group", "y_true", "y_pred", "score", "threshold", "latency_ms"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(pred_rows)

    rep_thresh = float(np.mean(list(thresholds_by_group.values())))
    _save_plots(out_dir, eval_scores, eval_labels, rep_thresh, cm_list, axis_fp_summary)

    if update_manifest_thresholds:
        model_manifest["thresholds"] = thresholds_by_group
        model_manifest["threshold_status"] = calib_method
        model_manifest["calibrated_at"] = utc_now_iso()
        save_json(model_dir / "model_manifest.json", model_manifest)

    print(f"\n=== Evaluation: {model_manifest['tag']} ({view_mode}) ===")
    print(status_msg)
    print(f"Threshold method : {calib_method}")
    print(f"Thresholds       : {thresholds_by_group}")
    print(f"Metrics          : {json.dumps(metrics, indent=2)}")
    print(f"Axis FP summary  : {json.dumps(axis_fp_summary, indent=2)}")
    print(f"Saved report to  : {out_dir}")
    return report


def compare_models(reports: list[dict[str, Any]], results_dir: Path) -> None:
    """Compare global vs view-grouped models and save recommendation (Phase 8)."""
    if len(reports) < 2:
        return
    scored = []
    for rep in reports:
        m = rep.get("metrics", {})
        auroc = m.get("image_auroc")
        f1 = m.get("f1_score")
        fpr = m.get("false_positive_rate")
        # Rank by (F1, AUROC, -FPR) when defects exist; else by (-FPR)
        key = (
            f1 if f1 is not None else -1.0,
            auroc if auroc is not None else -1.0,
            -(fpr if fpr is not None else 1.0),
        )
        scored.append((key, rep))
    scored.sort(key=lambda item: item[0], reverse=True)
    best = scored[0][1]
    comparison = {
        "compared_at": utc_now_iso(),
        "recommended_model_tag": best["model_tag"],
        "recommended_view_mode": best["view_mode"],
        "candidates": [
            {
                "model_tag": r["model_tag"],
                "view_mode": r["view_mode"],
                "metrics": r.get("metrics"),
                "axis_fp": r.get("rotation_axis_false_positives"),
            }
            for r in reports
        ],
    }
    save_json(results_dir / "rotation_variability_comparison.json", comparison)
    print(f"\nRecommended model on validation data: {best['model_tag']} (mode={best['view_mode']})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate trained PaDiM + ResNet18 models")
    ap.add_argument("--model-dir", nargs="+", default=None, help="One or more model directories under models/")
    ap.add_argument("--dataset-dir", default=str(DATASET_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--backend", choices=("auto", "onnx", "torch"), default="auto")
    ap.add_argument("--no-update-manifest", action="store_true")
    args = ap.parse_args()

    if args.model_dir:
        model_dirs = [Path(p) for p in args.model_dir]
    else:
        models_root = MODELS_DIR
        model_dirs = sorted(
            p for p in models_root.iterdir() if p.is_dir() and (p / "model_manifest.json").exists()
        )
        if not model_dirs:
            raise FileNotFoundError(f"No trained models with model_manifest.json found in {models_root}")

    reports = []
    for mdir in model_dirs:
        rep = evaluate_model(
            model_dir=mdir,
            dataset_dir=Path(args.dataset_dir),
            results_dir=Path(args.results_dir),
            backend=args.backend,
            update_manifest_thresholds=not args.no_update_manifest,
        )
        reports.append(rep)
    compare_models(reports, Path(args.results_dir))


if __name__ == "__main__":
    main()
