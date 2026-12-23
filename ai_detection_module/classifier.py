"""Lightweight AI-likeness classifier (global, image-level).

A small, fast model on top of (forensic [+ deep]) feature vectors -- feasible on
a T4 and robust with modest data.

IMPORTANT (honesty contract):
  * There is NO heuristic fallback that invents a score. If the model is not
    trained, `predict_likeness` returns None and `status` is "untrained". The
    pipeline then reports classification = "uncertain" with an explicit
    model_status, and emits a null ai_likeness -- never a fabricated number.
  * train() uses StratifiedGroupKFold by source/generator so no generator
    straddles train/val: a leakage-safe estimate of cross-generator
    generalization. Nothing here hard-codes an accuracy figure.
"""
from __future__ import annotations
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score


class AILikenessClassifier:
    def __init__(self):
        self.model = None
        self.status = "untrained"        # "untrained" | "trained"
        self.meta = {}                    # feature dim, training report, etc.

    @property
    def is_trained(self) -> bool:
        return self.status == "trained" and self.model is not None

    # ------------------------------------------------------------------ train
    def train(self, X, y, groups=None, n_splits=5, C=1.0, verbose=True):
        X = np.asarray(X, np.float32); y = np.asarray(y, int)
        pipe = Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, C=C))])
        report = {"n_samples": int(len(y)),
                  "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
                  "feature_dim": int(X.shape[1])}
        if groups is not None and len(set(groups)) >= 2:
            g = np.asarray(groups)
            per_class_groups = [len(set(g[y == c])) for c in np.unique(y)]
            k = max(2, min(n_splits, min(per_class_groups)))
            scores = cross_val_score(pipe, X, y, cv=StratifiedGroupKFold(k),
                                     groups=g, scoring="roc_auc")
            report["cv_auc_mean"] = float(scores.mean())
            report["cv_auc_std"] = float(scores.std())
            report["cv_type"] = (f"StratifiedGroupKFold(k={k}) by source "
                                 "(leakage-safe, class-balanced)")
        else:
            report["cv_type"] = "no groups supplied -> fit only, no CV estimate"
        pipe.fit(X, y)
        self.model = pipe
        self.status = "trained"
        self.meta = report
        if verbose:
            print("[classifier]", report)
        return report

    # ---------------------------------------------------------------- predict
    def _check_dim(self, X):
        want = self.meta.get("feature_dim")
        if want is not None and X.shape[1] != want:
            raise ValueError(
                f"Feature dimension mismatch: classifier was trained on {want}-d "
                f"features but got {X.shape[1]}-d. A model trained WITH CLIP+DINOv2 "
                f"needs torch+transformers installed (deep features available); a "
                f"forensic-only model needs Config(use_deep=False).")

    def predict_likeness(self, feat):
        """Return ai_likeness in [0,1] if trained, else None (status=untrained)."""
        if not self.is_trained:
            return None
        feat = np.asarray(feat, np.float32).reshape(1, -1)
        self._check_dim(feat)
        return float(self.model.predict_proba(feat)[0, 1])

    def predict_batch(self, X):
        """Vectorised probabilities for evaluation; raises if untrained."""
        if not self.is_trained:
            raise RuntimeError("Classifier is untrained; train() before evaluating.")
        X = np.asarray(X, np.float32)
        self._check_dim(X)
        return self.model.predict_proba(X)[:, 1]

    # ------------------------------------------------------------- persistence
    def save(self, path):
        """Save. '.json' -> portable (scikit-learn-version independent);
        anything else -> joblib pickle (needs the same scikit-learn version)."""
        if str(path).lower().endswith(".json"):
            return self.save_portable(path)
        import joblib
        joblib.dump({"model": self.model, "status": self.status,
                     "meta": self.meta}, path)

    def save_portable(self, path):
        """Write StandardScaler + LogisticRegression parameters as plain JSON.

        Lets a model trained on Colab load on any machine (Windows laptop) with
        any scikit-learn version -- inference only needs numpy."""
        import json
        if not self.is_trained:
            raise RuntimeError("Cannot export an untrained classifier.")
        sc = self.model.named_steps["scale"]; lr = self.model.named_steps["clf"]
        d = {"format": "aawf-logreg-v1", "status": self.status, "meta": self.meta,
             "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
             "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
             "classes": [int(c) for c in lr.classes_]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f)

    @classmethod
    def load(cls, path):
        if str(path).lower().endswith(".json"):
            return cls.load_portable(path)
        import joblib
        obj = cls(); d = joblib.load(path)
        obj.model = d["model"]; obj.status = d.get("status", "untrained")
        obj.meta = d.get("meta", {})
        return obj

    @classmethod
    def load_portable(cls, path):
        import json
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("format") != "aawf-logreg-v1":
            raise ValueError(f"{path}: not an aawf-logreg-v1 classifier file")
        obj = cls()
        obj.model = _PortableLogReg(d["scaler_mean"], d["scaler_scale"],
                                    d["coef"], d["intercept"], d["classes"])
        obj.status = d.get("status", "trained"); obj.meta = d.get("meta", {})
        return obj


class _PortableLogReg:
    """numpy-only stand-in for Pipeline(StandardScaler, LogisticRegression)."""

    def __init__(self, mean, scale, coef, intercept, classes):
        self.mean = np.asarray(mean, np.float64)
        self.scale = np.asarray(scale, np.float64)
        self.coef = np.asarray(coef, np.float64)
        self.intercept = float(intercept)
        if list(classes) != [0, 1]:
            raise ValueError(f"expected classes [0, 1], got {classes}")

    def predict_proba(self, X):
        z = ((np.asarray(X, np.float64) - self.mean) / self.scale) @ self.coef + self.intercept
        p1 = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        return np.stack([1 - p1, p1], axis=1)
