"""Deep semantic features: CLIP + DINOv2 global embeddings.

Rationale: recent AI-detection work finds that general-purpose pretrained
feature spaces (CLIP, DINO) generalise to *unseen* generators better than
artefact detectors trained on one generator, and need little data to fit a
light classifier on top. We already extract CLIP and DINOv2 elsewhere in the
AAWF pipeline, so reusing them here is nearly free.

This module imports cleanly even when torch / transformers are absent (e.g. the
dev sandbox). `DeepFeatureExtractor(...).available` tells the pipeline whether
deep features are live; if not, the pipeline runs on forensic features alone.

On Google Colab T4:
    pip install torch torchvision transformers
and the two models download from the Hugging Face hub automatically.
"""
from __future__ import annotations
import numpy as np
from PIL import Image

from .config import Config


class DeepFeatureExtractor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.available = False
        self._clip = self._clip_proc = None
        self._dino = self._dino_proc = None
        self._torch = None
        if not cfg.use_deep:
            return
        try:
            import torch
            from transformers import (CLIPModel, CLIPProcessor,
                                      AutoModel, AutoImageProcessor)
            self._torch = torch
            dev = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.device = dev
            self._clip = CLIPModel.from_pretrained(cfg.clip_model).to(dev).eval()
            self._clip_proc = CLIPProcessor.from_pretrained(cfg.clip_model)
            self._dino = AutoModel.from_pretrained(cfg.dino_model).to(dev).eval()
            self._dino_proc = AutoImageProcessor.from_pretrained(cfg.dino_model)
            self.available = True
        except Exception as e:                      # torch missing or no network
            self.reason = f"{type(e).__name__}: {e}"
            self.available = False

    @staticmethod
    def _as_tensor(out):
        """get_image_features returns a tensor in transformers 4.x; some newer
        versions return a model-output object. Accept both."""
        if hasattr(out, "dim"):
            return out
        for k in ("image_embeds", "pooler_output"):
            v = getattr(out, k, None)
            if v is not None:
                return v
        raise TypeError(f"Unexpected CLIP output type: {type(out).__name__}")

    def global_embedding_batch(self, rgbs) -> np.ndarray | None:
        """[N, clip_dim + dino_dim] L2-normalised embeddings for a list of RGB
        uint8 arrays, or None if deep features are unavailable."""
        if not self.available:
            return None
        torch = self._torch
        imgs = [Image.fromarray(np.ascontiguousarray(r)) for r in rgbs]
        with torch.no_grad():
            ci = self._clip_proc(images=imgs, return_tensors="pt").to(self.device)
            cemb = self._as_tensor(self._clip.get_image_features(**ci)).float()
            cemb = cemb / (cemb.norm(dim=-1, keepdim=True) + 1e-8)

            di = self._dino_proc(images=imgs, return_tensors="pt").to(self.device)
            demb = self._dino(**di).last_hidden_state[:, 0].float()   # CLS token
            demb = demb / (demb.norm(dim=-1, keepdim=True) + 1e-8)
        return torch.cat([cemb, demb], dim=1).cpu().numpy().astype(np.float32)

    def global_embedding(self, rgb: np.ndarray) -> np.ndarray | None:
        """Concatenated L2-normalised CLIP + DINOv2 image embedding, or None."""
        if not self.available:
            return None
        return self.global_embedding_batch([rgb])[0]

    def dim(self) -> int:
        e = self.global_embedding(np.zeros((16, 16, 3), np.uint8)) if self.available else None
        return 0 if e is None else int(e.shape[0])

    def patch_embeddings_by_crop(self, rgb, geom):
        """Per-patch deep embedding by running each patch crop through the models.

        Colab-only (needs torch + weights). Simple and correct but O(n_patches)
        forward passes; fine at research scale. Returns [n_patches, dim] or None.
        """
        if not self.available:
            return None
        import numpy as np
        ys, xs, p = geom
        vecs = []
        for y in ys:
            for x in xs:
                crop = rgb[y:y + p, x:x + p]
                e = self.global_embedding(crop)
                vecs.append(e if e is not None else np.zeros(self.dim(), np.float32))
        return np.asarray(vecs, np.float32)
