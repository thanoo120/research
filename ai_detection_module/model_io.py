"""Save / load a trained global detector as a self-describing folder ("bundle").

    <bundle>/
      global_ai_clf.json      portable weights (numpy-only inference, any sklearn)
      global_ai_clf.joblib    sklearn pickle (same sklearn version only; optional)
      model_card.json         config, feature spec, threshold, metrics, data, versions

The model card records everything needed to reproduce the training-time features
at inference (resolution, CLIP/DINOv2 model ids, feature dim) so a mismatch is
caught loudly instead of silently producing meaningless scores.
"""
from __future__ import annotations
import json
import os
import platform
from dataclasses import asdict

from .config import Config
from .classifier import AILikenessClassifier

CARD = "model_card.json"
CLF_JSON = "global_ai_clf.json"
CLF_JOBLIB = "global_ai_clf.joblib"


def _versions() -> dict:
    v = {"python": platform.python_version()}
    for mod in ("numpy", "sklearn", "cv2", "skimage", "PIL", "torch", "transformers"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", "?")
        except Exception:
            v[mod] = None
    return v


def save_bundle(out_dir: str, clf: AILikenessClassifier, cfg: Config, *,
                threshold: float, uses_deep: bool, deep_dim: int,
                metrics: dict | None = None, data: dict | None = None,
                notes: list[str] | None = None, name: str = "global_ai_detector") -> str:
    os.makedirs(out_dir, exist_ok=True)
    clf.save_portable(os.path.join(out_dir, CLF_JSON))
    clf.save(os.path.join(out_dir, CLF_JOBLIB))
    card = {
        "name": name,
        "task": "binary: 1 = AI-generated, 0 = real",
        "score_meaning": "P(image is AI-generated) from logistic regression",
        "decision_threshold": float(threshold),
        "uses_deep_features": bool(uses_deep),
        "feature_dim": int(clf.meta.get("feature_dim", -1)),
        "deep_dim": int(deep_dim),
        "config": asdict(cfg),
        "training_report": clf.meta,
        "metrics": metrics or {},
        "data": data or {},
        "versions": _versions(),
        "notes": notes or [],
    }
    with open(os.path.join(out_dir, CARD), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, default=str)
    return out_dir


def load_bundle(bundle_dir: str, device: str | None = None):
    """Return (classifier, cfg, card). Prefers the portable JSON weights."""
    with open(os.path.join(bundle_dir, CARD), encoding="utf-8") as f:
        card = json.load(f)
    known = set(Config.__dataclass_fields__)
    cfg = Config(**{k: v for k, v in card["config"].items() if k in known})
    cfg.use_deep = bool(card["uses_deep_features"])
    if device is not None:
        cfg.device = device
    p_json = os.path.join(bundle_dir, CLF_JSON)
    clf = AILikenessClassifier.load(p_json if os.path.exists(p_json)
                                    else os.path.join(bundle_dir, CLF_JOBLIB))
    return clf, cfg, card
