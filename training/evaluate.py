#!/usr/bin/env python3
"""Evaluate a trained model honestly and write reports/.

    python3 training/evaluate.py [--model models/radial_padim_v5]

Good balls:   the leave-one-out HELD-OUT scores written by train.py (each good image scored by a
              model that never saw it).
Defect balls: scored by the final model (defects are never used for training or the threshold).

Writes reports/:
    scores.csv          every image: class, score, threshold, verdict, suspected type, hottest point
    hist.png            score distribution, good vs defect, threshold line
    defect_heatmaps.jpg every defect image: crop | heatmap overlay with the hottest point marked
    good_heatmaps.jpg   the same for the good images (held-out models)
    EVALUATION.md       numbers + limitations
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from thangaball import ballprep  # noqa: E402
from thangaball.detector import suspected_type  # noqa: E402
from thangaball.features import FeatureExtractor  # noqa: E402
from thangaball.radial_padim import Accumulator, RadialPadim  # noqa: E402
from training.train import augmented_crops, load_wide, read_index, WIDE_BALL  # noqa: E402


def overlay(crop: np.ndarray, amap: np.ndarray, thr: float, label: str, hot: tuple[int, int]) -> np.ndarray:
    norm = np.clip(amap / (2 * thr) * 255, 0, 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    m = ballprep.ball_mask(crop.shape[0])
    vis = crop.copy()
    vis[m] = (0.55 * crop[m] + 0.45 * heat[m]).astype(np.uint8)
    cont, _ = cv2.findContours((amap >= thr).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cont, -1, (255, 255, 255), 1)
    cv2.circle(vis, hot, 9, (255, 0, 255), 2)
    pair = np.concatenate([crop, vis], axis=1)
    cv2.rectangle(pair, (0, 0), (pair.shape[1] - 1, 15), (20, 20, 20), -1)
    cv2.putText(pair, label, (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
    return pair


def sheet(tiles: list[np.ndarray], cols: int, path: Path) -> None:
    if not tiles:
        return
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    s = np.full((rows * h, cols * w, 3), 30, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        s[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    cv2.imwrite(str(path), cv2.cvtColor(s, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """Probability that a random defect scores higher than a random good ball."""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "models" / "radial_padim_v5"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "reports"))
    a = ap.parse_args()

    mdir, data, out = Path(a.model), Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((mdir / "model_manifest.json").read_text())
    thr = float(man["threshold"])
    final = RadialPadim.load(mdir / man["stats_file"])
    fx = FeatureExtractor((mdir / man["backbone"]).resolve())
    rows = read_index(data)
    good = [r for r in rows if r["class"] == "good" and r["included"] == "1"]
    defect = [r for r in rows if r["class"] == "defect" and r["included"] == "1"]

    # ---- held-out good (rebuild the leave-one-out models to also get their heatmaps)
    ids = final.ids
    rot, flip = man["augmentation"]["rotations"], man["augmentation"]["flip"]
    cn = bool(man.get("colour_norm", False))
    groups: dict[str, list[dict]] = {}
    for r in good:
        groups.setdefault(r["group"], []).append(r)
    gacc, gbase = {}, {}
    for g, grs in groups.items():
        acc = Accumulator(len(final.mean), final.mean.shape[1])
        for r in grs:
            feats = fx(augmented_crops(load_wide(data, r), rot, flip, cn))
            for f in feats:
                acc.add(f, ids)
            gbase.setdefault(g, []).append((r, feats[0]))
        gacc[g] = acc
    total = Accumulator(len(final.mean), final.mean.shape[1])
    for acc in gacc.values():
        total += acc

    results, good_tiles, defect_tiles = [], [], []
    for g in groups:
        acc = total.copy()
        acc -= gacc[g]
        m = RadialPadim.from_accumulator(acc, final.n_rings, final.n_sectors, final.grid,
                                         eps=float(man.get("covariance_eps", 0.01)))
        for r, f in gbase[g]:
            crop = ballprep.model_input(load_wide(data, r), WIDE_BALL, cn)
            s, amap = m.score(f)
            yx = np.unravel_index(int(np.argmax(amap)), amap.shape)
            hot = (int(yx[1]), int(yx[0]))
            verdict = "DEFECT" if s >= thr else "OK"
            results.append({"name": r["name"], "class": "good", "score": round(s, 3), "threshold": round(thr, 3),
                            "verdict": verdict, "correct": int(verdict == "OK"),
                            "suspected": suspected_type(amap, crop, thr) if verdict == "DEFECT" else "",
                            "hot_x": hot[0], "hot_y": hot[1], "scored_by": "held-out model"})
            good_tiles.append(overlay(crop, amap, thr, f"GOOD {r['name'].split('__')[-1][:18]} {s:.1f} {verdict}", hot))

    for r in defect:
        crop = ballprep.model_input(load_wide(data, r), WIDE_BALL, cn)
        s, amap = final.score(fx(crop)[0])
        yx = np.unravel_index(int(np.argmax(amap)), amap.shape)
        hot = (int(yx[1]), int(yx[0]))
        verdict = "DEFECT" if s >= thr else "OK"
        sus = suspected_type(amap, crop, thr) if verdict == "DEFECT" else ""
        results.append({"name": r["name"], "class": "defect", "score": round(s, 3), "threshold": round(thr, 3),
                        "verdict": verdict, "correct": int(verdict == "DEFECT"), "suspected": sus,
                        "hot_x": hot[0], "hot_y": hot[1], "scored_by": "final model"})
        defect_tiles.append(overlay(crop, amap, thr, f"DEFECT {r['name'].split('__')[-1][:16]} {s:.1f} {verdict}", hot))

    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    sheet(defect_tiles, 3, out / "defect_heatmaps.jpg")
    sheet(good_tiles, 3, out / "good_heatmaps.jpg")

    gs = np.array([r["score"] for r in results if r["class"] == "good"])
    ds = np.array([r["score"] for r in results if r["class"] == "defect"])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.4), dpi=130)
        bins = np.linspace(0, max(gs.max(), ds.max() if len(ds) else 0, thr) * 1.1, 30)
        ax.hist(gs, bins=bins, alpha=0.75, label=f"good (held-out, n={len(gs)})", color="#2f7d4f")
        if len(ds):
            ax.hist(ds, bins=bins, alpha=0.75, label=f"defect (n={len(ds)})", color="#b8402e")
        ax.axvline(thr, color="black", ls="--", lw=1.2, label=f"threshold {thr:.1f}")
        ax.set_xlabel("anomaly score (max inside the ball)")
        ax.set_ylabel("images")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "hist.png")
    except ImportError:
        print("matplotlib not installed: hist.png skipped")

    caught = int((ds >= thr).sum())
    false_alarms = int((gs >= thr).sum())
    au = auroc(gs, ds)
    summary = {
        "model": man["name"], "threshold": thr,
        "good_heldout": {"n": len(gs), "flagged": false_alarms, "min": float(gs.min()), "max": float(gs.max())},
        "defect": {"n": len(ds), "caught": caught,
                   "min": float(ds.min()) if len(ds) else None, "max": float(ds.max()) if len(ds) else None},
        "auroc": au,
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))

    md = [
        f"# Evaluation: {man['name']}",
        "",
        f"Training data: {man['training_data']['good_images']} good images "
        f"({man['training_data'].get('source_note') or 'source not recorded'}).",
        f"Threshold: **{thr:.2f}** ({man['threshold_method']}).",
        "",
        "| | Images | Flagged as defect | Score range |",
        "|---|---:|---:|---|",
        f"| Good balls (each scored by a model that never saw it) | {len(gs)} | {false_alarms} | {gs.min():.1f} – {gs.max():.1f} |",
        f"| Defect balls | {len(ds)} | {caught} | {ds.min():.1f} – {ds.max():.1f} |" if len(ds) else "| Defect balls | 0 | – | – |",
        "",
        f"AUROC (held-out good vs defect): **{au:.3f}** (1.0 = every defect scores above every good ball).",
        "",
        "Check `defect_heatmaps.jpg` by eye: a defect only counts as found if the magenta circle "
        "(hottest point) sits on the real defect.",
        "",
        "## Choosing the threshold (trade-off)",
        "",
        "Lower threshold = more defects caught, but more good balls sent to REWORK. The model's "
        "default is the strict one (no good ball flagged in the held-out test). For each threshold below, "
        "the good-ball numbers come from held-out scores.",
        "",
        "| Threshold | Defects caught | Good balls flagged (false REWORK) |",
        "|---:|---:|---:|",
    ]
    cands = sorted({thr, *np.percentile(gs, [90, 75, 50]).round(2).tolist()}, reverse=True)
    for t in cands:
        md.append(f"| {t:.2f}{' (model default)' if t == thr else ''} | {int((ds >= t).sum())}/{len(ds)} | "
                  f"{int((gs >= t).sum())}/{len(gs)} |")
    md += [
        "",
        "Change it with `python3 training/set_threshold.py <value>`; the choice belongs to the client "
        "(cost of a missed defect vs cost of re-checking a good ball).",
        "",
        "## Per image",
        "",
        "| Image | Class | Score | Verdict | Suspected type |",
        "|---|---|---:|---|---|",
    ]
    for r in sorted(results, key=lambda r: (r["class"], -r["score"])):
        md.append(f"| {r['name'].split('__')[-1]} | {r['class']} | {r['score']:.1f} | {r['verdict']} | {r['suspected']} |")
    (out / "EVALUATION.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
