"""Radial PaDiM.

Classic PaDiM fits one Gaussian per pixel position, which needs the object in the same place
and orientation in every image, and hundreds of images. A ball can turn any way, so here the
feature vectors are pooled by REGION: rings around the ball centre (optionally split into angular
sectors when the lighting has a fixed direction, as on the rig). Each region gets one Gaussian
(mean + covariance) fitted on good balls only. A patch is scored by its Mahalanobis distance to
its region's Gaussian; the frame score is the highest value inside the scored disc.

Statistics are accumulated as sums, so per-image contributions can be removed again for honest
leave-one-out testing on small datasets.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import ballprep


@dataclass
class Accumulator:
    n_regions: int
    dim: int
    count: np.ndarray = field(init=False)
    s1: np.ndarray = field(init=False)
    s2: np.ndarray = field(init=False)

    def __post_init__(self):
        self.count = np.zeros(self.n_regions, np.float64)
        self.s1 = np.zeros((self.n_regions, self.dim), np.float64)
        self.s2 = np.zeros((self.n_regions, self.dim, self.dim), np.float64)

    def add(self, feats: np.ndarray, ids: np.ndarray) -> None:
        """feats (C, h, w) of one crop; ids (h, w) region index, -1 = ignore."""
        c = feats.reshape(feats.shape[0], -1).T.astype(np.float64)    # (P, C)
        flat = ids.ravel()
        for k in range(self.n_regions):
            x = c[flat == k]
            if len(x):
                self.count[k] += len(x)
                self.s1[k] += x.sum(0)
                self.s2[k] += x.T @ x

    def __iadd__(self, other: "Accumulator"):
        self.count += other.count
        self.s1 += other.s1
        self.s2 += other.s2
        return self

    def __isub__(self, other: "Accumulator"):
        self.count -= other.count
        self.s1 -= other.s1
        self.s2 -= other.s2
        return self

    def copy(self) -> "Accumulator":
        a = Accumulator(self.n_regions, self.dim)
        a.count, a.s1, a.s2 = self.count.copy(), self.s1.copy(), self.s2.copy()
        return a


class RadialPadim:
    """Gaussian per region + scoring."""

    def __init__(self, mean: np.ndarray, inv_cov: np.ndarray, n_rings: int, n_sectors: int,
                 grid: int, size: int = ballprep.SIZE, mask_frac: float = ballprep.MASK_FRAC,
                 pad: float = ballprep.PAD, blur_sigma: float = 4.0) -> None:
        self.mean = mean.astype(np.float32)          # (R, C)
        self.inv_cov = inv_cov.astype(np.float32)    # (R, C, C)
        self.n_rings, self.n_sectors = n_rings, n_sectors
        self.grid, self.size = grid, size
        self.mask_frac, self.pad, self.blur_sigma = mask_frac, pad, blur_sigma
        self.ids = ballprep.region_ids(grid, n_rings, n_sectors, mask_frac, pad)
        self.mask_full = ballprep.ball_mask(size, mask_frac, pad)

    # ------------------------------------------------------------------ fit
    @staticmethod
    def from_accumulator(acc: Accumulator, n_rings: int, n_sectors: int, grid: int,
                         eps: float = 0.01, **kw) -> "RadialPadim":
        R, C = acc.n_regions, acc.dim
        if np.any(acc.count < C + 1):
            bad = np.where(acc.count < C + 1)[0].tolist()
            raise ValueError(f"not enough patches in regions {bad} (need > {C}); use fewer rings/sectors")
        mean = acc.s1 / acc.count[:, None]
        inv = np.empty((R, C, C))
        for k in range(R):
            cov = (acc.s2[k] - acc.count[k] * np.outer(mean[k], mean[k])) / (acc.count[k] - 1)
            inv[k] = np.linalg.inv(cov + eps * np.eye(C))
        return RadialPadim(mean, inv, n_rings, n_sectors, grid, **kw)

    # ------------------------------------------------------------------ score
    def anomaly_map(self, feats: np.ndarray) -> np.ndarray:
        """feats (C, h, w) -> smoothed anomaly map (size x size), 0 outside the scored disc."""
        C, h, w = feats.shape
        x = feats.reshape(C, -1).T                           # (P, C)
        d = np.zeros(h * w, np.float32)
        flat = self.ids.ravel()
        for k in range(len(self.mean)):
            sel = flat == k
            if not sel.any():
                continue
            delta = x[sel] - self.mean[k]
            d[sel] = np.sqrt(np.maximum(np.einsum("pc,cd,pd->p", delta, self.inv_cov[k], delta), 0))
        m = d.reshape(h, w)                                  # 0 outside the scored disc
        m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        m = cv2.GaussianBlur(m, (0, 0), self.blur_sigma)
        m[~self.mask_full] = 0.0
        return m

    def score(self, feats: np.ndarray) -> tuple[float, np.ndarray]:
        amap = self.anomaly_map(feats)
        return float(amap[self.mask_full].max()), amap

    # ------------------------------------------------------------------ io
    def save(self, path) -> None:
        np.savez_compressed(path, mean=self.mean, inv_cov=self.inv_cov,
                            n_rings=self.n_rings, n_sectors=self.n_sectors, grid=self.grid,
                            size=self.size, mask_frac=self.mask_frac, pad=self.pad,
                            blur_sigma=self.blur_sigma)

    @staticmethod
    def load(path) -> "RadialPadim":
        z = np.load(path)
        return RadialPadim(z["mean"], z["inv_cov"], int(z["n_rings"]), int(z["n_sectors"]),
                           int(z["grid"]), int(z["size"]), float(z["mask_frac"]), float(z["pad"]),
                           float(z["blur_sigma"]))
