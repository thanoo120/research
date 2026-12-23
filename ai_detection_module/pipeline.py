"""AIDetectionModule -- Stage 0 before AAWF.

    Input image (+ optional registered original)
      -> forensic features (always) + deep features (Colab, if available)
      -> global AI-likeness classifier     (fully-AI, blind)
      -> patch AI-edit classifier          (localized AI edits, calibrated)
      -> reference change map               (where suspect differs from original)
      -> classification + heatmap -> AAWF-ready JSON

Honesty contract enforced in code:
  * Untrained global model  -> ai_likeness = null, classification = "uncertain",
    model_status.global = "untrained". No fabricated number is ever emitted.
  * change != AI            -> a reference change is attributed to AI only by the
    trained patch classifier; without it, a localized change stays "uncertain".
  * accurate meanings       -> every score field documents what produced it.
"""
from __future__ import annotations
import json
import numpy as np
import cv2
from PIL import Image

from .config import Config
from . import features_forensic as ff
from .features_deep import DeepFeatureExtractor
from .featurize import global_features
from . import alignment as al
from . import heatmap as hm
from .classifier import AILikenessClassifier
from .patch_classifier import PatchAIClassifier


def _load_rgb(path_or_arr, cfg: Config) -> np.ndarray:
    if isinstance(path_or_arr, np.ndarray):
        rgb = path_or_arr
    else:
        rgb = np.asarray(Image.open(path_or_arr).convert("RGB"))
    h, w = rgb.shape[:2]
    scale = cfg.work_size / max(h, w)
    if scale < 1.0:
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def _grid_to_full(grid, geom, out_hw):
    ys, xs, p = geom
    H, W = out_hw
    small = cv2.resize(grid, (len(xs), len(ys)), interpolation=cv2.INTER_NEAREST) \
        if grid.shape != (len(ys), len(xs)) else grid
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)


class AIDetectionModule:
    def __init__(self, cfg: Config | None = None,
                 classifier: AILikenessClassifier | None = None,
                 patch_classifier: PatchAIClassifier | None = None,
                 deep: DeepFeatureExtractor | None = None):
        self.cfg = cfg or Config()
        self.clf = classifier or AILikenessClassifier()
        self.patch_clf = patch_classifier          # may be None
        self.deep = deep if deep is not None else DeepFeatureExtractor(self.cfg)

    # ---------------------------------------------------------------- features
    def features(self, rgb: np.ndarray) -> np.ndarray:
        # same code path as training (featurize.py): optional resize to the
        # classifier's training resolution, forensic vector [+ CLIP/DINOv2]
        return global_features(rgb, self.cfg, self.deep)

    # ----------------------------------------------------------------- analyze
    def analyze(self, image, original=None, heatmap_path: str | None = None) -> dict:
        cfg = self.cfg
        rgb = _load_rgb(image, cfg)
        H, W = rgb.shape[:2]
        caveats = ["Outputs are probabilistic indicators of generative-AI "
                   "involvement, not proof of AI origin."]

        # ---- 1. global AI-likeness (blind, fully-AI) ----
        feat = self.features(rgb)
        ai_like = self.clf.predict_likeness(feat)          # None if untrained
        global_untrained = ai_like is None
        if global_untrained:
            caveats.append("Global classifier is UNTRAINED: ai_likeness is null "
                           "and no fully-AI judgement is made. Train it first.")

        # ---- 2. patch AI-edit grid (calibrated, if a patch model is trained) ----
        patch_grid = patch_geom = None
        patch_full = None
        patch_trained = bool(self.patch_clf and self.patch_clf.is_trained)
        if patch_trained:
            patch_grid, patch_geom = self.patch_clf.predict_grid(rgb, cfg, self.deep)
            if patch_grid is not None:
                patch_full = _grid_to_full(patch_grid, patch_geom, (H, W))

        # forensic patch map (viz fallback only; self-normalised)
        fgrid, _, fgeom = ff.patch_forensic_scores(rgb, cfg)
        forensic_full = hm.grid_to_full(fgrid, fgeom, (H, W))

        # ---- 3. reference-aware change localisation ----
        mode = "blind"
        change_full = None
        ref_info = None
        localized_change = False
        changed_area = 0.0
        region_ai_like = None
        if original is not None:
            orig = _load_rgb(original, cfg)
            aligned, ok = al.align_to_reference(rgb, orig)
            change_full = cv2.resize(al.change_map(aligned, orig), (W, H),
                                     interpolation=cv2.INTER_LINEAR)
            mode = "reference_aware"
            change_mask = change_full > 0.5
            changed_area = float(change_mask.mean())
            localized_change = changed_area >= cfg.t_partial_area
            attribution = "pending_patch_classifier"
            if patch_trained and patch_full is not None and change_mask.any():
                region_ai_like = float(patch_full[change_mask].mean())
                attribution = ("likely_ai" if region_ai_like >= cfg.t_region_ai
                               else "likely_non_ai")
            ref_info = {"aligned": bool(ok),
                        "changed_area_fraction": round(changed_area, 4),
                        "region_ai_likeness": (None if region_ai_like is None
                                               else round(region_ai_like, 4)),
                        "edit_ai_attribution": attribution}
            caveats.append("Reference change map shows WHERE the suspect differs "
                           "from the original; AI-vs-manual attribution of that "
                           "change comes only from the trained patch classifier.")

        # ---- 4. blind localized edits (needs trained patch classifier) ----
        blind_localized = False
        blind_region_score = None
        blind_area = 0.0
        if patch_trained and patch_full is not None and original is None:
            suspect = patch_full >= cfg.patch_suspect_thresh
            blind_area = float(suspect.mean())
            # "localized" = a MINORITY region is AI-suspect; whole-image coverage
            # is handled by the global fully-AI branch instead.
            blind_localized = cfg.t_partial_area <= blind_area <= cfg.t_partial_area_max
            if suspect.any():
                blind_region_score = float(patch_full[suspect].mean())

        # ---- 5. heatmap ----
        deep_layer = patch_full if patch_full is not None else None
        heat, forensic_suspect_area = hm.build_heatmap(
            (H, W), cfg, forensic_full=(None if deep_layer is not None else forensic_full),
            change_full=change_full, deep_full=deep_layer)
        heatmap_calibrated = deep_layer is not None
        heatmap_file = None
        if heatmap_path:
            Image.fromarray(hm.colorize(heat, rgb)).save(heatmap_path)
            heatmap_file = heatmap_path

        # ---- 6. decision ----
        label, conf, note = self._decide(
            ai_like, localized_change, region_ai_like,
            blind_localized, blind_region_score)
        if note:
            caveats.append(note)

        # ---- 7. AAWF-ready payload (schema 0.2) ----
        model_status = {"global": self.clf.status,
                        "patch": (self.patch_clf.status if self.patch_clf else "absent"),
                        "deep_features": "available" if self.deep.available else "unavailable"}
        ai_edit_score = None if ai_like is None else round(float(ai_like), 4)

        out = {
            "schema_version": cfg.schema_version,
            "mode": mode,
            "image_size": [W, H],
            "classification": label,
            "ai_likeness": ai_edit_score,       # null when global model untrained
            "ai_likeness_meaning": "P(image is fully AI-generated); null if global model untrained",
            "class_confidences": {k: round(float(v), 4) for k, v in conf.items()},
            "model_status": model_status,
            "signals": {
                "global": {"ai_likeness": ai_edit_score,
                           "status": self.clf.status,
                           "feature_dim": int(feat.shape[0])},
                "patch": {"status": (self.patch_clf.status if self.patch_clf else "absent"),
                          "blind_localized_edit": bool(blind_localized),
                          "blind_region_ai_likeness": (None if blind_region_score is None
                                                       else round(blind_region_score, 4))},
                "reference": ref_info,
                "forensic_heatmap": {
                    "suspect_area_fraction": round(float(forensic_suspect_area), 4),
                    "calibrated": heatmap_calibrated,
                    "note": ("patch-classifier scores" if heatmap_calibrated
                             else "self-normalised forensic map; visualisation only")},
            },
            "heatmap": {"available": heatmap_file is not None,
                        "path": heatmap_file,
                        "calibrated": heatmap_calibrated},
            "aawf": {
                "ai_edit_score": ai_edit_score,
                "region_ai_edit_score": (ref_info["region_ai_likeness"] if ref_info
                                         else (None if blind_region_score is None
                                               else round(blind_region_score, 4))),
                "localized_change": bool(localized_change or blind_localized),
                "attack_type_hint": self._attack_hint(label, localized_change or blind_localized),
            },
            "caveats": caveats,
        }
        return out

    # ------------------------------------------------------------- attack hint
    @staticmethod
    def _attack_hint(label, localized):
        if label in ("fully_ai_generated", "partially_ai_modified"):
            return "generative_ai_edit"
        if localized:
            return "localized_edit_unattributed"
        return "none"

    # ----------------------------------------------------------------- decide
    def _decide(self, ai_like, localized_change, region_ai_like,
                blind_localized, blind_region_score):
        """Evidence -> label. Returns (label, confidences, note)."""
        cfg = self.cfg
        note = None

        # --- reference-mode localized change takes priority ---
        if localized_change:
            if region_ai_like is None:
                note = ("Localized change present but no trained patch classifier "
                        "to attribute it; returning 'uncertain'.")
                label = "uncertain"
            elif region_ai_like >= cfg.t_region_ai:
                label = "partially_ai_modified"
            else:
                note = "Localized change scores as a non-AI (manual) edit."
                label = "uncertain"
        # --- blind fully-AI from the global model (whole-image) comes first ---
        elif ai_like is not None and ai_like >= cfg.t_fully_ai:
            label = "fully_ai_generated"
        # --- blind localized AI edit: a MINORITY region looks AI (trained patch) ---
        elif blind_localized and blind_region_score is not None:
            label = ("partially_ai_modified" if blind_region_score >= cfg.t_region_ai
                     else "uncertain")
            if label == "uncertain":
                note = "Localized patches flagged but below AI-edit threshold."
        elif ai_like is None:
            note = "Global model untrained; cannot judge fully-AI."
            label = "uncertain"
        elif ai_like <= cfg.t_authentic:
            label = "authentic"
        else:
            label = "uncertain"

        # confidences for reporting (documented, not a second model)
        if ai_like is None:
            p_fully = p_auth = 0.0
        else:
            p_fully = max(0.0, ai_like - cfg.t_fully_ai) / (1 - cfg.t_fully_ai + 1e-6)
            p_auth = max(0.0, cfg.t_authentic - ai_like) / (cfg.t_authentic + 1e-6)
        reg = region_ai_like if region_ai_like is not None else blind_region_score
        p_partial = reg if (label == "partially_ai_modified" and reg is not None) else \
                    (0.3 if label == "uncertain" and (localized_change or blind_localized) else 0.0)
        conf = {"authentic": p_auth, "fully_ai_generated": p_fully,
                "partially_ai_modified": p_partial}
        s = sum(conf.values())
        if s > 0:
            conf = {k: v / s for k, v in conf.items()}
        else:
            # untrained / fully ambiguous -> explicit uncertainty, not fake authentic
            conf = {"authentic": 0.0, "fully_ai_generated": 0.0,
                    "partially_ai_modified": 0.0}
        return label, conf, note


def to_json(d: dict, indent=2) -> str:
    return json.dumps(d, indent=indent)
