"""Find the ball, crop it to a fixed square, and describe the ring geometry used for scoring.

Every part of the system (dataset preparation, training, evaluation and the live dashboard)
calls these functions, so a frame is always prepared the same way.

Geometry of a prepared crop (size S x S):
    ball centre   = crop centre
    ball radius   = S / (2 * PAD)            (PAD = 1.15 -> ball fills 87 % of the crop width)
    scored area   = radius <= MASK_FRAC * ball radius  (the rim is blurred and reflects the
                    surroundings, so it is never scored)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

PAD = 1.15          # crop half-width in ball radii
MASK_FRAC = 0.80    # scored disc, in ball radii
SIZE = 224          # model input size (px)
STRIDE = 4          # feature-map stride of ResNet18 layer1 at this size -> 56 x 56 grid


@dataclass
class Ball:
    x: float   # centre, full-image px
    y: float
    r: float   # radius, full-image px
    score: float = 0.0

    def as_dict(self) -> dict:
        return {"x": round(self.x, 1), "y": round(self.y, 1), "r": round(self.r, 1), "score": round(self.score, 3)}


# ----------------------------------------------------------------------------- loading
def load_rgb(path) -> np.ndarray:
    """Load an image as RGB uint8, applying the EXIF orientation (phone photos)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"))


# ----------------------------------------------------------------------------- detection
def _circle_score(gray: np.ndarray, grad: np.ndarray, x: float, y: float, r: float) -> float:
    """How ball-like a candidate circle is.

    A ball is a smooth, bright disc with a strong edge all round. A circle drawn on a textured
    floor has a busy inside and no consistent edge, so it scores low even if its edges are strong.
    """
    H, W = gray.shape
    # work in a window around the candidate only (fast)
    x0, y0 = max(0, int(x - 1.5 * r) - 2), max(0, int(y - 1.5 * r) - 2)
    x1, y1 = min(W, int(x + 1.5 * r) + 3), min(H, int(y + 1.5 * r) + 3)
    vis_w, vis_h = W, H
    gray, grad = gray[y0:y1, x0:x1], grad[y0:y1, x0:x1]
    x, y = x - x0, y - y0
    h, w = gray.shape
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    edge_samples = []
    for k in (0.97, 1.0, 1.03):                      # tolerate a slightly wrong radius
        px = np.clip((x + k * r * np.cos(t)).astype(int), 0, w - 1)
        py = np.clip((y + k * r * np.sin(t)).astype(int), 0, h - 1)
        edge_samples.append(grad[py, px])
    edge_all = np.max(np.stack(edge_samples), axis=0)
    edge = float(np.percentile(edge_all, 30))          # most of the circumference must be an edge
    yy, xx = np.ogrid[:h, :w]
    d = np.hypot(xx - x, yy - y)
    inside_m = d <= 0.75 * r
    ring_m = (d >= 1.15 * r) & (d <= 1.45 * r)
    if inside_m.sum() < 20 or ring_m.sum() < 20:
        return 0.0
    busy = float(np.median(grad[inside_m]))            # texture inside the candidate
    contrast = float(np.median(gray[inside_m]) - np.median(gray[ring_m]))
    px = x + x0 + r * np.cos(t)
    py = y + y0 + r * np.sin(t)
    vis = float(np.mean((px > 0) & (px < vis_w - 1) & (py > 0) & (py < vis_h - 1)))
    return edge / (busy + 4.0) * (1.0 + max(0.0, contrast) / 25.0) * vis ** 3


def _refine_circle(gray_b: np.ndarray, grad: np.ndarray, x: float, y: float, r: float,
                   best_s: float) -> tuple[float, float, float, float]:
    """Local hill-climb refinement of circle centre and radius."""
    for step in (0.06, 0.03):
        improved = True
        while improved:
            improved = False
            for dx, dy, dr in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                cx, cy, cr = x + dx * step * r, y + dy * step * r, r * (1 + dr * step)
                sc = _circle_score(gray_b, grad, cx, cy, cr)
                if sc > best_s * 1.001:
                    best_s, x, y, r, improved = sc, cx, cy, cr, True
    return best_s, x, y, r


def _hough_candidates(gray: np.ndarray, gray_b: np.ndarray, rmin: int, rmax: int,
                      heavy: bool) -> list[tuple[float, float, float]]:
    cands: list[tuple[float, float, float]] = []
    p2_list = (40, 28) if heavy else (40,)
    for p2 in p2_list:
        c = cv2.HoughCircles(gray_b, cv2.HOUGH_GRADIENT, dp=1.5, minDist=max(8, rmin),
                             param1=90, param2=p2, minRadius=rmin, maxRadius=rmax)
        if c is not None:
            cands += [tuple(v) for v in c[0][:25]]
    sig_list = (2, 4) if heavy else (2,)
    blur_p2 = (30, 20) if heavy else (30,)
    for sig in sig_list:
        gb = cv2.GaussianBlur(gray, (0, 0), sig)
        for p2 in blur_p2:
            c = cv2.HoughCircles(gb, cv2.HOUGH_GRADIENT, dp=1.2, minDist=10,
                                 param1=60, param2=p2, minRadius=rmin, maxRadius=rmax)
            if c is not None:
                cands += [tuple(v) for v in c[0][:30]]
    return cands


def _blob_candidates(gray_b: np.ndarray, rmin: int, rmax: int) -> list[tuple[float, float, float]]:
    cands: list[tuple[float, float, float]] = []
    _, bw = cv2.threshold(gray_b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, _, stats, cent = cv2.connectedComponentsWithStats(bw)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < np.pi * rmin ** 2 * 0.5:
            continue
        r_eq = np.sqrt(area / np.pi)
        if rmin <= r_eq <= rmax:
            cands.append((float(cent[i][0]), float(cent[i][1]), float(r_eq)))
    return cands


def find_ball(rgb: np.ndarray, r_range: tuple[float, float] | None = None,
              hint: Ball | None = None, thorough: bool = False) -> Ball | None:
    """Locate the (white) ball. Returns centre and radius in full-image pixels, or None.

    r_range:  optional (min, max) radius as a fraction of the short image side
              (the rig knows the ball size after framing calibration -> faster, fewer mistakes).
    hint:     optional previous detection, checked first when thorough=False.
    thorough: score every candidate (slower; used for dataset preparation, where backgrounds
              vary). Live frames use a fast hint / single-pass path first.
    """
    h0, w0 = rgb.shape[:2]
    max_side = 512.0 if thorough else 256.0
    s = min(1.0, max_side / max(h0, w0))
    small = rgb if s == 1.0 else cv2.resize(rgb, (max(1, int(w0 * s)), max(1, int(h0 * s))),
                                            interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.medianBlur(gray, 5)
    gx = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    short = min(gray.shape)
    lo, hi = r_range if r_range else (1 / 14, 1 / 2.05)
    rmin, rmax = max(6, int(short * lo)), max(8, int(short * hi))

    # Fast path for live streams: refine the previous ball position before running Hough.
    if not thorough and hint is not None:
        hx, hy, hr = hint.x * s, hint.y * s, hint.r * s
        if rmin <= hr <= rmax:
            hs = _circle_score(gray_b, grad, hx, hy, hr)
            if hs >= 3.0:
                best_s, rx, ry, rr = _refine_circle(gray_b, grad, hx, hy, hr, hs)
                if rmin <= rr <= rmax and best_s >= max(4.0, hint.score * 0.5):
                    return Ball(float(rx / s), float(ry / s), float(rr / s), float(best_s))

    cands = _hough_candidates(gray, gray_b, rmin, rmax, heavy=thorough)
    cands += _blob_candidates(gray_b, rmin, rmax)
    if not thorough and not cands:
        cands = _hough_candidates(gray, gray_b, rmin, rmax, heavy=True)

    def _pick_best(cand_list: list[tuple[float, float, float]]) -> tuple[float, tuple[float, float, float]] | None:
        uniq = set(cand_list) if thorough else {(round(x / 2) * 2, round(y / 2) * 2, round(r / 2) * 2)
                                                for x, y, r in cand_list}
        if hint is not None:
            uniq.add((hint.x * s, hint.y * s, hint.r * s))
        if not uniq:
            return None
        if thorough:
            short_list = list(uniq)
        else:
            t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            H, W = grad.shape

            def edge_only(c):
                x, y, r = c
                px = np.clip((x + r * np.cos(t)).astype(int), 0, W - 1)
                py = np.clip((y + r * np.sin(t)).astype(int), 0, H - 1)
                return float(np.percentile(grad[py, px], 30))

            short_list = sorted(uniq, key=edge_only, reverse=True)[:24]
        scored = sorted(((_circle_score(gray_b, grad, *c), c) for c in short_list), reverse=True)
        return scored[0] if scored and scored[0][0] > 0 else None

    top = _pick_best(cands)
    if (top is None or top[0] < 3.0) and not thorough:
        heavy = _hough_candidates(gray, gray_b, rmin, rmax, heavy=True)
        top_heavy = _pick_best(cands + heavy)
        if top_heavy is not None and (top is None or top_heavy[0] > top[0]):
            top = top_heavy
    if top is None:
        return None
    best_s, x, y, r = _refine_circle(gray_b, grad, *top[1], top[0])
    return Ball(float(x / s), float(y / s), float(r / s), float(best_s))


# ----------------------------------------------------------------------------- cropping
def crop_to_ball(rgb: np.ndarray, ball: Ball, size: int = SIZE, pad: float = PAD,
                 angle_deg: float = 0.0, flip: bool = False) -> np.ndarray:
    """Square crop centred on the ball, ball radius = size / (2 * pad).

    angle_deg / flip rotate or mirror the ball about its centre (training augmentation).
    Sampling is done straight from the original image, so rotation never adds black corners
    unless the ball touches the image edge.
    """
    k = size / (2.0 * pad * ball.r)
    m = cv2.getRotationMatrix2D((ball.x, ball.y), angle_deg, k)
    m[0, 2] += size / 2.0 - ball.x
    m[1, 2] += size / 2.0 - ball.y
    out = cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    if flip:
        out = out[:, ::-1].copy()
    return out


def normalize_colour(crop: np.ndarray, target: float = 180.0, mask_frac: float = MASK_FRAC) -> np.ndarray:
    """Scale each colour channel so the median of the scored disc is `target`.

    Removes white-balance and exposure differences between pictures (a bluish or darker picture
    of a good ball is still a good ball). Shapes, scratches, pits and stains are kept, because they
    are local and barely move the median.
    """
    m = ball_mask(crop.shape[0], mask_frac)
    f = crop.astype(np.float32)
    med = np.median(f[m], axis=0)
    f *= target / np.maximum(med, 1.0)
    return np.clip(f, 0, 255).astype(np.uint8)


def model_input(rgb: np.ndarray, ball: Ball, colour_norm: bool = True, angle_deg: float = 0.0,
                flip: bool = False, size: int = SIZE, pad: float = PAD) -> np.ndarray:
    """The exact crop the model sees: centred on the ball, fixed scale, optionally colour-normalised.
    Training, evaluation and live inspection all call this."""
    crop = crop_to_ball(rgb, ball, size, pad, angle_deg, flip)
    return normalize_colour(crop) if colour_norm else crop


# ----------------------------------------------------------------------------- geometry
def radius_grid(n: int, pad: float = PAD) -> np.ndarray:
    """Normalised radius (1.0 = ball edge) of each cell centre on an n x n grid over the crop."""
    c = (np.arange(n) + 0.5) / n * 2.0 - 1.0          # -1..1 across the crop
    xx, yy = np.meshgrid(c, c)
    return np.hypot(xx, yy) * pad


def angle_grid(n: int) -> np.ndarray:
    c = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    xx, yy = np.meshgrid(c, c)
    return (np.arctan2(yy, xx) + 2 * np.pi) % (2 * np.pi)


def ball_mask(n: int = SIZE, mask_frac: float = MASK_FRAC, pad: float = PAD) -> np.ndarray:
    """Boolean n x n mask of the scored disc."""
    return radius_grid(n, pad) <= mask_frac


def region_ids(n: int, n_rings: int, n_sectors: int = 1, mask_frac: float = MASK_FRAC,
               pad: float = PAD) -> np.ndarray:
    """Region index (ring * n_sectors + sector) for each cell of an n x n grid; -1 outside the mask."""
    rho = radius_grid(n, pad)
    ring = np.minimum((rho / mask_frac * n_rings).astype(int), n_rings - 1)
    sector = np.minimum((angle_grid(n) / (2 * np.pi) * n_sectors).astype(int), n_sectors - 1)
    ids = ring * n_sectors + sector
    ids[rho > mask_frac] = -1
    return ids


# ----------------------------------------------------------------------------- quality
def ball_quality(crop: np.ndarray, mask_frac: float = MASK_FRAC) -> dict:
    """Brightness, clipping and sharpness inside the scored disc of a prepared crop."""
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = ball_mask(g.shape[0], mask_frac)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    return {
        "brightness": round(float(g[m].mean()), 1),
        "clipped_pct": round(float((g[m] >= 250).mean() * 100), 2),
        "sharpness": round(float(lap[m].var()), 1),
    }
