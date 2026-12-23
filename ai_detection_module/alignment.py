"""Reference-aware comparison.

When a registered original is available we align the suspect image to it and
compute a change map. This answers *where* the two images differ -- it does NOT
by itself say the change is AI. The pipeline then re-scores the changed regions
for AI-likeness, keeping "changed" and "changed-by-AI" as separate judgments.
"""
from __future__ import annotations
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim


def align_to_reference(suspect_rgb: np.ndarray, original_rgb: np.ndarray):
    """Warp `suspect` onto `original`'s frame using ORB + homography.

    Returns (aligned_suspect_rgb, ok). Falls back to a plain resize if too few
    correspondences are found (ok=False signals low-confidence alignment).
    """
    H, W = original_rgb.shape[:2]
    sus = cv2.resize(suspect_rgb, (W, H), interpolation=cv2.INTER_AREA)
    g1 = cv2.cvtColor(sus, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(4000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        return sus, False

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(d1, d2), key=lambda m: m.distance)[:200]
    if len(matches) < 12:
        return sus, False

    src = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    M, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if M is None:
        return sus, False
    aligned = cv2.warpPerspective(sus, M, (W, H))
    return aligned, True


def change_map(aligned_suspect_rgb: np.ndarray, original_rgb: np.ndarray) -> np.ndarray:
    """Per-pixel change score in [0,1] combining SSIM dissimilarity and abs diff."""
    a = cv2.cvtColor(aligned_suspect_rgb, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    _, ssim_map = ssim(a, b, full=True)
    dissim = 1.0 - ssim_map                                   # high => different
    absdiff = np.abs(a.astype(np.float32) - b.astype(np.float32)) / 255.0
    change = 0.5 * dissim + 0.5 * absdiff
    change = np.clip(change, 0, 1)
    return change.astype(np.float32)
