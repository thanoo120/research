"""Single source of truth for the GLOBAL feature vector.

Training (Colab notebook), the pipeline, and local inference (predict_local)
all call these functions, so the features a saved classifier sees at inference
are computed exactly as they were at training time.

    vector = [forensic global_vector (42-d)] + [CLIP (512) + DINOv2 (384)]   (deep optional)
"""
from __future__ import annotations
import numpy as np
import cv2

from .config import Config
from . import features_forensic as ff


_INTERP = {"area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4,
           "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}


def prepare_global(rgb: np.ndarray, cfg: Config) -> np.ndarray:
    """Bring an image to the classifier's training resolution (cfg.global_input_size).

    Images already at that size are returned unchanged (no crop / re-encode), so
    CIFAKE images go through exactly the training-time path."""
    rgb = np.ascontiguousarray(rgb)
    s = cfg.global_input_size
    if not s or rgb.shape[:2] == (s, s):
        return rgb
    if cfg.global_center_crop:
        h, w = rgb.shape[:2]; m = min(h, w)
        rgb = rgb[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m]
    mode = cfg.global_resize_interp
    if mode == "auto":
        interp = cv2.INTER_AREA if max(rgb.shape[:2]) > s else cv2.INTER_CUBIC
    else:
        interp = _INTERP[mode]
    rgb = cv2.resize(rgb, (s, s), interpolation=interp)
    if cfg.global_jpeg_quality:
        from io import BytesIO
        from PIL import Image
        buf = BytesIO()
        Image.fromarray(rgb).save(buf, "JPEG", quality=int(cfg.global_jpeg_quality))
        rgb = np.asarray(Image.open(BytesIO(buf.getvalue())).convert("RGB"))
    return np.ascontiguousarray(rgb)


def forensic_dim(cfg: Config) -> int:
    return len(ff.global_vector_names(cfg))


def global_features(rgb: np.ndarray, cfg: Config, deep=None) -> np.ndarray:
    """Global feature vector for one RGB uint8 image."""
    return global_features_batch([rgb], cfg, deep, progress=False)[0]


def global_features_batch(rgbs, cfg: Config, deep=None, progress: bool = True,
                          batch_size: int | None = None) -> np.ndarray:
    """[N, d] global features. Deep part is extracted in GPU batches if available."""
    use_deep = deep is not None and getattr(deep, "available", False)
    bs = batch_size or cfg.deep_batch_size
    n = len(rgbs)
    it = range(0, n, bs)
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, total=(n + bs - 1) // bs, desc="features")
        except ImportError:
            pass
    out = []
    for i in it:
        chunk = [prepare_global(r, cfg) for r in rgbs[i:i + bs]]
        F = np.stack([ff.global_vector(r, cfg) for r in chunk])
        if use_deep:
            F = np.concatenate([F, deep.global_embedding_batch(chunk)], axis=1)
        out.append(F.astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, forensic_dim(cfg)), np.float32)
