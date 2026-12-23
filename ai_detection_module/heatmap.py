"""Assemble a suspected-AI-edit heatmap from one or more weak per-region cues.

Inputs can include: the forensic patch grid, a reference change map (when an
original is available), and -- on Colab -- a deep patch AI-score grid. They are
combined, smoothed, and upsampled to image resolution. We also report the
fraction of the image flagged as suspect, which the decision stage uses to
separate "localized partial edit" from "clean".
"""
from __future__ import annotations
import numpy as np
import cv2

from .config import Config


def grid_to_full(grid: np.ndarray, geom, out_hw) -> np.ndarray:
    """Expand a per-patch score grid back to a full-resolution map."""
    ys, xs, p = geom
    H, W = out_hw
    acc = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            acc[y:y + p, x:x + p] += grid[iy, ix]
            cnt[y:y + p, x:x + p] += 1.0
    cnt[cnt == 0] = 1.0
    return acc / cnt


def build_heatmap(out_hw, cfg: Config, forensic_full=None,
                  change_full=None, deep_full=None):
    """Weighted blend of available cues -> (heatmap[0,1], suspect_area_fraction).

    Weights are deliberate: a reference change map, when present, is the
    strongest locator of *what moved*; forensic and deep cues say whether the
    moved region looks synthetic. With no reference, forensic+deep carry it.
    """
    H, W = out_hw
    layers, weights = [], []
    if change_full is not None:
        layers.append(change_full); weights.append(0.5)
    if deep_full is not None:
        layers.append(deep_full); weights.append(0.35)
    if forensic_full is not None:
        layers.append(forensic_full); weights.append(0.3 if change_full is not None else 0.6)

    if not layers:
        return np.zeros((H, W), np.float32), 0.0

    w = np.array(weights, np.float32); w /= w.sum()
    hm = np.zeros((H, W), np.float32)
    for L, wi in zip(layers, w):
        hm += wi * cv2.resize(L, (W, H), interpolation=cv2.INTER_LINEAR)

    k = cfg.heatmap_blur | 1
    hm = cv2.GaussianBlur(hm, (k, k), 0)
    mn, mx = hm.min(), hm.max()
    hm = (hm - mn) / (mx - mn + 1e-6)

    suspect_area = float((hm >= cfg.suspect_thresh).mean())
    return hm.astype(np.float32), suspect_area


def colorize(hm: np.ndarray, base_rgb: np.ndarray) -> np.ndarray:
    """Overlay the heatmap on the image for a human-readable PNG."""
    cmap = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
    over = (0.55 * base_rgb + 0.45 * cmap).astype(np.uint8)
    return over
