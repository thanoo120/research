"""Pixel- and patch-level ground-truth labels for Phase 2 (partial-edit detection).

Why this module exists: the v1 helper labelled every pixel outside an edit mask
as AUTHENTIC. That is wrong for *fully regenerated* inpainting (e.g. TGIF
SD2-fr / SDXL-fr), where the whole image passed through the generator's VAE:
measured on TGIF test samples, 99.6 % of SDXL-fr out-of-mask pixels differ from
the original (median |diff| 25 grey levels), versus ~0.2 % for spliced images.

Pixel classes (uint8 label map):
    AUTHENTIC        0  camera pixels, untouched
    NON_AI_EDIT      1  pixels changed by a non-generative operation
                        (copy-move target, splice from a real photo, classical inpainting)
    AI_GENERATED     2  content synthesised by a generative model (inpainted region,
                        or every pixel of a fully AI-generated image)
    AI_REGENERATED   3  original content re-synthesised by a generator without a
                        semantic change (outside the mask in fully-regenerated inpainting)
    IGNORE         255  boundary band / feathered blend / unknown -> excluded from
                        training targets and from localisation metrics

A manipulation (classes 1-3) is NOT evidence of AI by itself; only classes 2-3 are
AI. Image-level classes are derived from the edit kind, never from pixel diffs.
"""
from __future__ import annotations
import numpy as np
import cv2

AUTHENTIC, NON_AI_EDIT, AI_GENERATED, AI_REGENERATED, IGNORE = 0, 1, 2, 3, 255
PIXEL_CLASS_NAMES = {AUTHENTIC: "authentic", NON_AI_EDIT: "non_ai_edit",
                     AI_GENERATED: "ai_generated", AI_REGENERATED: "ai_regenerated"}
N_PIXEL_CLASSES = 4

# edit kind -> (label inside mask, label outside mask, image-level class)
EDIT_KINDS = {
    "authentic":       (None,          AUTHENTIC,      "authentic"),
    "non_ai":          (NON_AI_EDIT,   AUTHENTIC,      "non_ai_manipulated"),
    "ai_spliced":      (AI_GENERATED,  AUTHENTIC,      "partially_ai_modified"),
    "ai_regenerated":  (AI_GENERATED,  AI_REGENERATED, "partially_ai_modified"),
    "fully_ai":        (None,          AI_GENERATED,   "fully_ai_generated"),
}
IMAGE_CLASSES = ["authentic", "non_ai_manipulated", "partially_ai_modified", "fully_ai_generated"]


def image_class(edit_kind: str) -> str:
    return EDIT_KINDS[_check(edit_kind)][2]


def _check(edit_kind):
    if edit_kind not in EDIT_KINDS:
        raise ValueError(f"edit_kind must be one of {list(EDIT_KINDS)}, got {edit_kind!r}. "
                         "It must come from dataset metadata (e.g. TGIF '-sp' -> 'ai_spliced', "
                         "'-fr' -> 'ai_regenerated'), never be guessed from pixels.")
    return edit_kind


def pixel_label_map(shape_hw, edit_kind: str, mask=None, boundary_px: int = 4,
                    soft_low: int = 16, soft_high: int = 240) -> np.ndarray:
    """Build the HxW uint8 label map for one image.

    mask: HxW, white (>0) = edited region (TGIF / DEFACTO polarity, verified).
          Soft masks (e.g. TGIF Photoshop masks with feathered borders): values in
          (soft_low, soft_high) are blended pixels -> IGNORE.
    boundary_px: band on both sides of the hard mask edge -> IGNORE (blending,
          resampling and annotation imprecision make edge pixels ambiguous).
    """
    inside, outside, _ = EDIT_KINDS[_check(edit_kind)]
    H, W = shape_hw
    lab = np.full((H, W), outside, np.uint8)
    if inside is None:                       # authentic / fully AI: no region
        return lab
    if mask is None:
        raise ValueError(f"edit_kind {edit_kind!r} needs a mask")
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != (H, W):
        raise ValueError(f"mask {m.shape} does not match image {(H, W)}: pair by exact size, "
                         "do not resize masks silently")
    m = m.astype(np.float32)
    if m.max() <= 1.0:
        m = m * 255.0
    hard = m >= 128
    lab[hard] = inside
    if boundary_px > 0:
        k = np.ones((2 * boundary_px + 1, 2 * boundary_px + 1), np.uint8)
        h8 = hard.astype(np.uint8)
        band = (cv2.dilate(h8, k) - cv2.erode(h8, k)).astype(bool)
        lab[band] = IGNORE
    lab[(m > soft_low) & (m < soft_high)] = IGNORE
    return lab


def patch_class_fractions(label_map: np.ndarray, geom) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch fractions of each pixel class among NON-ignored pixels, plus the
    ignored fraction. Returns (frac [n_patches, 4], ignored [n_patches]) in the
    same row order as features_forensic.patch_feature_matrix (row-major ys, xs)."""
    ys, xs, p = geom
    fr, ig = [], []
    for y in ys:
        for x in xs:
            blk = label_map[y:y + p, x:x + p].ravel()
            valid = blk[blk != IGNORE]
            ig.append(1.0 - valid.size / max(1, blk.size))
            fr.append(np.bincount(valid, minlength=N_PIXEL_CLASSES)[:N_PIXEL_CLASSES] / max(1, valid.size))
    return np.asarray(fr, np.float32), np.asarray(ig, np.float32)


def hard_patch_labels(frac: np.ndarray, ignored: np.ndarray, edit_thresh: float = 0.25,
                      max_ignored: float = 0.5) -> np.ndarray:
    """Hard patch label, or -1 to skip. Edited content wins if it covers >= edit_thresh
    of the valid pixels; a patch with a smaller edited share is ambiguous (skipped);
    AUTHENTIC requires 100 % authentic valid pixels. AI_GENERATED is checked before
    NON_AI_EDIT so a patch is never called non-AI when it contains AI content."""
    y = np.full(len(frac), -1, int)
    for i, (f, g) in enumerate(zip(frac, ignored)):
        if g > max_ignored:
            continue
        if f[AI_GENERATED] >= edit_thresh:
            y[i] = AI_GENERATED
        elif f[NON_AI_EDIT] >= edit_thresh:
            y[i] = NON_AI_EDIT
        elif f[AI_GENERATED] > 0 or f[NON_AI_EDIT] > 0:
            continue
        elif f[AI_REGENERATED] >= 0.999:
            y[i] = AI_REGENERATED
        elif f[AUTHENTIC] >= 0.999:
            y[i] = AUTHENTIC
    return y
