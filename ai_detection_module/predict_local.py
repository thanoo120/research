"""Run a trained global AI-image detector locally (CPU) on new images.

Score individual images / folders:
    python -m ai_detection_module.predict_local --model models\\cifake_deep img1.jpg my_folder

Evaluate on a labelled folder (sub-folders real/ and ai/ -- 'fake' also accepted):
    python -m ai_detection_module.predict_local --model models\\cifake_deep --eval-dir test_images

Features are computed with exactly the training-time code (featurize.py) at the
training resolution recorded in the model card. A model trained on CIFAKE has
only seen 32x32 CIFAR-style images from ONE generator (Stable Diffusion 1.4):
its scores on other images are an out-of-distribution test, not a validated
detector output.
"""
from __future__ import annotations
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

from .model_io import load_bundle
from .featurize import global_features_batch
from . import metrics

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
AI_DIRS = {"ai", "fake", "ai_generated", "generated", "synthetic"}
REAL_DIRS = {"real", "authentic", "camera"}


def _iter_images(path):
    if os.path.isfile(path):
        yield path
        return
    for root, _, files in os.walk(path):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                yield os.path.join(root, f)


def _load(path):
    try:
        return np.asarray(Image.open(path).convert("RGB"))
    except Exception as e:
        print(f"  [skip] {path}: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def _labelled(eval_dir):
    items = []
    for sub in sorted(os.listdir(eval_dir)):
        full = os.path.join(eval_dir, sub)
        if not os.path.isdir(full):
            continue
        key = sub.lower()
        lbl = 1 if key in AI_DIRS else 0 if key in REAL_DIRS else None
        if lbl is None:
            print(f"  [ignore] folder '{sub}' (use real/ or ai/)", file=sys.stderr)
            continue
        items += [(p, lbl) for p in _iter_images(full)]
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="bundle folder (has model_card.json)")
    ap.add_argument("inputs", nargs="*", help="image files or folders")
    ap.add_argument("--eval-dir", help="folder with real/ and ai/ sub-folders")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the model card's decision threshold")
    ap.add_argument("--csv", help="write per-image scores to this CSV")
    ap.add_argument("--batch-size", type=int, default=16)
    g = ap.add_argument_group("preprocessing of images that are not already at the "
                              "training size (defaults = training-time behaviour)")
    g.add_argument("--resize-interp", choices=["auto", "area", "cubic", "lanczos",
                                               "linear", "nearest"], default=None)
    g.add_argument("--center-crop", action="store_true",
                   help="crop to a centred square before resizing (no squashing)")
    g.add_argument("--jpeg-quality", type=int, default=None,
                   help="re-encode at this JPEG quality after resizing (CIFAKE: 75)")
    args = ap.parse_args(argv)
    if not args.inputs and not args.eval_dir:
        ap.error("give image paths/folders and/or --eval-dir")

    clf, cfg, card = load_bundle(args.model, device="cpu")
    if args.resize_interp: cfg.global_resize_interp = args.resize_interp
    if args.center_crop: cfg.global_center_crop = True
    if args.jpeg_quality: cfg.global_jpeg_quality = args.jpeg_quality
    thr = card["decision_threshold"] if args.threshold is None else args.threshold
    print(f"model      : {card['name']}  ({args.model})")
    print(f"features   : {card['feature_dim']}-d, deep={card['uses_deep_features']}, "
          f"input {cfg.global_input_size}x{cfg.global_input_size}")
    print(f"preprocess : resize={cfg.global_resize_interp} center_crop={cfg.global_center_crop} "
          f"jpeg_quality={cfg.global_jpeg_quality}  (applied only to images not already "
          f"{cfg.global_input_size}x{cfg.global_input_size})")
    print(f"threshold  : {thr:.4f}  (score >= threshold -> AI)")
    tm = card.get("metrics", {}).get("test_at_threshold") or {}
    if tm:
        print(f"trained on : {card.get('data', {}).get('dataset', '?')} -- test "
              f"ROC-AUC {tm.get('roc_auc')}, FPR {tm.get('false_positive_rate')} "
              "(in-distribution only)")

    deep = None
    if card["uses_deep_features"]:
        from .features_deep import DeepFeatureExtractor
        print("loading CLIP + DINOv2 on CPU (first run downloads ~0.7 GB) ...")
        deep = DeepFeatureExtractor(cfg)
        if not deep.available:
            sys.exit("ERROR: this model needs CLIP+DINOv2 but they failed to load: "
                     f"{getattr(deep, 'reason', '?')}\n"
                     "Install them with:  .venv\\Scripts\\python.exe -m pip install "
                     "-r requirements-deep-cpu.txt")

    items = [(p, None) for src in args.inputs for p in _iter_images(src)]
    if args.eval_dir:
        items += _labelled(args.eval_dir)
    loaded = [(p, l, im) for p, l in items if (im := _load(p)) is not None]
    if not loaded:
        sys.exit("no readable images found")

    X = global_features_batch([im for _, _, im in loaded], cfg, deep,
                              progress=len(loaded) > 20, batch_size=args.batch_size)
    scores = clf.predict_batch(X)

    print(f"\n{'P(AI)':>7}  {'pred':<5} {'true':<5} file")
    rows = []
    for (p, lbl, im), s in zip(loaded, scores):
        pred = "AI" if s >= thr else "real"
        true = "" if lbl is None else ("AI" if lbl == 1 else "real")
        print(f"{s:7.4f}  {pred:<5} {true:<5} {p}")
        rows.append({"file": p, "p_ai": f"{s:.6f}", "pred": pred, "true": true,
                     "orig_size": f"{im.shape[1]}x{im.shape[0]}"})

    lab = [(lbl, s) for (_, lbl, _), s in zip(loaded, scores) if lbl is not None]
    if lab:
        y = np.array([l for l, _ in lab]); sc = np.array([s for _, s in lab])
        print()
        print(metrics.pretty(metrics.binary_report(y, sc, threshold=thr),
                             f"Local evaluation on {args.eval_dir} "
                             f"({int((y == 1).sum())} AI / {int((y == 0).sum())} real):"))
        if len(y) < 100:
            print("  NOTE: fewer than 100 labelled images -- these metrics have wide "
                  "uncertainty; treat them as a sanity check, not a result.")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"\nwrote {args.csv}")

    print("\nCaveat: indicators only, not proof. A CIFAKE-trained model has seen only "
          "32x32 images from one generator (SD 1.4); results on other images are an "
          "out-of-distribution test.")


if __name__ == "__main__":
    main()
