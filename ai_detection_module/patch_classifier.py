"""Trained patch-level AI-editing classifier.

Goal: decide whether a *localized change* is likely AI-generated vs. an ordinary
(manual) edit -- the piece v1 deliberately could not do. It scores each patch
and returns a calibrated per-patch AI-likeness grid, which:
  * drives the AI-edit heatmap (replacing the self-normalised forensic one), and
  * lets the pipeline attribute a reference change map region to AI vs. manual.

Training data = patches labelled AI-edited (1) vs. authentic (0). Build them by
inpainting regions of real photos (patches overlapping the inpaint mask -> 1,
patches fully outside -> 0). Group by SOURCE IMAGE so patches from one image
never straddle train/test (leakage-safe).

Features: forensic per-patch vector (runs anywhere) optionally concatenated with
deep per-patch embeddings (Colab). Model: RandomForest (handles the small,
non-linear forensic feature space well) inside a calibrated wrapper.
"""
from __future__ import annotations
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from .config import Config
from . import features_forensic as ff


class PatchAIClassifier:
    def __init__(self):
        self.model = None
        self.status = "untrained"
        self.meta = {}

    @property
    def is_trained(self) -> bool:
        return self.status == "trained" and self.model is not None

    # ------------------------------------------------------------------ train
    def train(self, X, y, groups=None, n_splits=5, verbose=True, uses_deep=False,
              label_scheme="binary_v1"):
        """uses_deep=True only if X includes deep per-patch embeddings
        (DeepFeatureExtractor.patch_embeddings_by_crop) after the 8 forensic
        columns; predict_grid then builds the same features at inference."""
        X = np.asarray(X, np.float32); y = np.asarray(y, int)
        rf = RandomForestClassifier(n_estimators=300, max_depth=None,
                                    class_weight="balanced", n_jobs=-1,
                                    random_state=0)
        report = {"n_patches": int(len(y)),
                  "n_ai": int((y == 1).sum()), "n_auth": int((y == 0).sum()),
                  "feature_dim": int(X.shape[1]), "uses_deep": bool(uses_deep),
                  "label_scheme": label_scheme,
                  "class_counts": {int(c): int((y == c).sum()) for c in np.unique(y)}}
        if groups is not None and len(set(groups)) >= 2:
            g = np.asarray(groups)
            per_class = [len(set(g[y == c])) for c in np.unique(y)]
            k = max(2, min(n_splits, min(per_class)))
            scores = cross_val_score(rf, X, y, cv=StratifiedGroupKFold(k),
                                     groups=g, scoring=("roc_auc" if len(np.unique(y)) == 2
                                                       else "roc_auc_ovr"))
            report["cv_auc_mean"] = float(scores.mean())
            report["cv_auc_std"] = float(scores.std())
            report["cv_type"] = f"StratifiedGroupKFold(k={k}) by source image"
        else:
            report["cv_type"] = "no groups -> fit only"
        rf.fit(X, y)
        self.model = rf
        self.status = "trained"
        self.meta = report
        if verbose:
            print("[patch_classifier]", report)
        return report

    # ---------------------------------------------------------------- predict
    def predict_grid(self, rgb, cfg: Config, deep=None):
        """Per-patch AI-likeness grid in [0,1] + geom, or (None, None) if untrained."""
        if not self.is_trained:
            return None, None
        X, geom, centers, _ = ff.patch_feature_matrix(rgb, cfg)
        # deep per-patch features ONLY if the model was trained with them;
        # otherwise the feature dimension would not match the trained model.
        if self.meta.get("uses_deep"):
            if deep is None or not getattr(deep, "available", False):
                raise RuntimeError("Patch classifier was trained with deep "
                                   "features but CLIP/DINOv2 are unavailable.")
            dp = deep.patch_embeddings_by_crop(rgb, geom)
            X = np.concatenate([X, dp], axis=1)
        want = self.meta.get("feature_dim")
        if want is not None and X.shape[1] != want:
            raise ValueError(f"Patch feature dim {X.shape[1]} != trained {want}")
        probs = self.ai_probability(self.model.predict_proba(X))
        ys, xs, p = geom
        grid = probs.reshape(len(ys), len(xs)).astype(np.float32)
        return grid, geom

    def predict_batch(self, X):
        if not self.is_trained:
            raise RuntimeError("Patch classifier untrained.")
        return self.ai_probability(self.model.predict_proba(np.asarray(X, np.float32)))

    def ai_probability(self, proba):
        """P(patch content is AI): legacy binary -> P(class 1); pixel4_v2 ->
        P(AI_GENERATED) + P(AI_REGENERATED). Never P(any manipulation)."""
        cls = list(self.model.classes_)
        if self.meta.get("label_scheme", "binary_v1") == "binary_v1":
            return proba[:, cls.index(1)]
        return sum(proba[:, cls.index(c)] for c in (2, 3) if c in cls)

    # ------------------------------------------------------------- persistence
    def save(self, path):
        import joblib
        joblib.dump({"model": self.model, "status": self.status,
                     "meta": self.meta}, path)

    @classmethod
    def load(cls, path):
        import joblib
        obj = cls(); d = joblib.load(path)
        obj.model = d["model"]; obj.status = d.get("status", "untrained")
        obj.meta = d.get("meta", {})
        return obj


# ------------------- helper: build patch labels from a mask ----------------- #

def patch_labels_from_mask(rgb, mask, cfg: Config, overlap_thresh: float = 0.25,
                           edit_kind: str | None = None, label_scheme: str = "binary_v1",
                           boundary_px: int = 4):
    """Patch features + labels for one training image. Returns (X, y, centers).

    edit_kind is REQUIRED (from dataset metadata): "authentic", "non_ai",
    "ai_spliced", "ai_regenerated" (fully regenerated inpainting) or "fully_ai".
    The v1 behaviour -- every out-of-mask patch labelled authentic -- is only
    correct for spliced edits; for "ai_regenerated" those patches are
    AI_REGENERATED (see labels.py).

    label_scheme:
      "pixel4_v2": y in {0 authentic, 1 non-AI edit, 2 AI generated, 3 AI regenerated}
      "binary_v1": legacy {0, 1 = edited-by-AI}; allowed only for edit kinds where it
                   is unambiguous (authentic / ai_spliced / fully_ai).
    """
    from . import labels as L
    if edit_kind is None:
        raise ValueError("edit_kind is required (it decides what out-of-mask pixels are); "
                         "see ai_detection_module/labels.py")
    X, geom, centers, _ = ff.patch_feature_matrix(rgb, cfg)
    lab = L.pixel_label_map(rgb.shape[:2], edit_kind, mask, boundary_px=boundary_px)
    frac, ign = L.patch_class_fractions(lab, geom)
    y4 = L.hard_patch_labels(frac, ign, edit_thresh=overlap_thresh)
    if label_scheme == "binary_v1":
        if edit_kind not in ("authentic", "ai_spliced", "fully_ai"):
            raise ValueError(f"binary_v1 cannot represent edit_kind {edit_kind!r}; use pixel4_v2")
        y = np.where(y4 == L.AI_GENERATED, 1, np.where(y4 == L.AUTHENTIC, 0, -1))
    elif label_scheme == "pixel4_v2":
        y = y4
    else:
        raise ValueError(label_scheme)
    keep = y >= 0
    cout = [(c[0], c[1]) for c, k in zip(centers, keep) if k]
    return X[keep].astype(np.float32), y[keep].astype(int), cout
