"""Local self-test (runs on CPU, no downloads).

Exercises the REAL training + evaluation code paths on SYNTHETIC images, so the
numbers below are produced by actual computation but are NOT a detection result
on real data -- they only prove the machinery works. Real numbers come from the
Colab notebook on CIFAKE/GenImage.

Covers: (1) untrained global model -> honest null, (2) trained global model +
full metric suite on a held-out source, (3) trained patch classifier + patch
metrics, (4) blind vs reference-aware analysis tested separately.
"""
from __future__ import annotations
import numpy as np, cv2

from ai_detection_module import (Config, AIDetectionModule, AILikenessClassifier,
                                 PatchAIClassifier, metrics, to_json)
from ai_detection_module import features_forensic as ff
from ai_detection_module import patch_classifier as pc

RNG = np.random.default_rng(42)


# --------------------------- synthetic generators -------------------------- #
def photo_like(seed, h=384, w=512):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (np.sin(xx / 60 + r.uniform(0, 3)) + np.cos(yy / 50) + 2) / 4 * 255
    img = np.stack([base, np.roll(base, 20, 1), np.roll(base, 40, 0)], -1)
    img += r.normal(0, 7, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    q = int(r.integers(80, 92))
    _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB)


def synthetic_like(seed, h=384, w=512):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    f = r.uniform(2.5, 3.5)
    patt = (np.sin(xx / f) * np.sin(yy / f) + 1) / 2 * 255
    img = np.stack([patt, np.sqrt(patt * 255), 255 - patt], -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def paste_edit(base, seed):
    r = np.random.default_rng(seed)
    out = base.copy(); H, W = out.shape[:2]
    ph, pw = int(r.integers(70, 110)), int(r.integers(90, 140))
    y, x = int(r.integers(0, H - ph)), int(r.integers(0, W - pw))
    out[y:y+ph, x:x+pw] = synthetic_like(seed, ph, pw)
    mask = np.zeros((H, W), np.uint8); mask[y:y+ph, x:x+pw] = 1
    return out, mask


# ------------------------------ 1+2. GLOBAL -------------------------------- #
def eval_global(cfg):
    print("=" * 72, "\n[1-2] GLOBAL AI-image classifier (synthetic, leakage-safe split)\n", "=" * 72)
    # sources: 4 cameras (authentic) + 4 generators (AI); hold out 1 of each
    rows = []
    for c in range(4):
        for k in range(6):
            rows.append((photo_like(100 + c*10 + k), 0, f"camera_{c}"))
    for g in range(4):
        for k in range(6):
            rows.append((synthetic_like(500 + g*10 + k), 1, f"gen_{g}"))
    X = np.array([ff.global_vector(im, cfg) for im, _, _ in rows], np.float32)
    y = np.array([lbl for _, lbl, _ in rows])
    src = np.array([s for _, _, s in rows])

    test_src = {"camera_3", "gen_3"}            # unseen sources held out
    te = np.array([s in test_src for s in src])
    tr = ~te

    clf = AILikenessClassifier()
    clf.train(X[tr], y[tr], groups=src[tr])
    scores = clf.predict_batch(X[te])
    rep = metrics.binary_report(y[te], scores, threshold=0.5)
    print(metrics.pretty(rep, "Held-out unseen-source test:"))
    return clf


# ------------------------------- 3. PATCH ---------------------------------- #
def eval_patch(cfg):
    print("\n" + "=" * 72, "\n[3] PATCH AI-edit classifier (synthetic inpaint-like, grouped by image)\n", "=" * 72)
    Xs, ys, grps = [], [], []
    imgs = []
    for i in range(14):
        base = photo_like(2000 + i)
        edited, mask = paste_edit(base, 3000 + i)
        imgs.append((edited, mask))
        Xp, yp, _ = pc.patch_labels_from_mask(edited, mask, cfg, edit_kind="ai_spliced")
        Xs.append(Xp); ys.append(yp); grps += [f"img_{i}"] * len(yp)
    X = np.concatenate(Xs); y = np.concatenate(ys); g = np.array(grps)

    test_imgs = {f"img_{i}" for i in range(11, 14)}    # hold out 3 whole images
    te = np.array([s in test_imgs for s in g]); tr = ~te

    pclf = PatchAIClassifier()
    pclf.train(X[tr], y[tr], groups=g[tr])
    sc = pclf.predict_batch(X[te])
    rep = metrics.binary_report(y[te], sc, threshold=0.5)
    print(metrics.pretty(rep, "Held-out-image patch test:"))
    return pclf


# --------------------------- 4. BLIND vs REFERENCE -------------------------- #
def eval_pipeline(cfg, clf, pclf):
    print("\n" + "=" * 72, "\n[4] Pipeline: untrained vs trained; blind vs reference-aware\n", "=" * 72)

    print("\n-- untrained global model (should be null + uncertain) --")
    bare = AIDetectionModule(cfg=cfg, classifier=AILikenessClassifier())
    r = bare.analyze(photo_like(9))
    print("ai_likeness:", r["ai_likeness"], "| class:", r["classification"],
          "| global:", r["model_status"]["global"])

    mod = AIDetectionModule(cfg=cfg, classifier=clf, patch_classifier=pclf)

    print("\n-- BLIND: authentic photo --")
    r = mod.analyze(photo_like(7))
    print("class:", r["classification"], "| ai_likeness:", r["ai_likeness"],
          "| hint:", r["aawf"]["attack_type_hint"])

    print("\n-- BLIND: fully synthetic --")
    r = mod.analyze(synthetic_like(7))
    print("class:", r["classification"], "| ai_likeness:", r["ai_likeness"],
          "| hint:", r["aawf"]["attack_type_hint"])

    print("\n-- REFERENCE-AWARE: AI-edited suspect vs original --")
    base = photo_like(55); suspect, _ = paste_edit(base, 777)
    r = mod.analyze(suspect, original=base)
    print("class:", r["classification"],
          "| changed_area:", r["signals"]["reference"]["changed_area_fraction"],
          "| region_ai_likeness:", r["signals"]["reference"]["region_ai_likeness"],
          "| attribution:", r["signals"]["reference"]["edit_ai_attribution"])

    print("\n-- REFERENCE-AWARE: manual (non-AI) edit: original vs re-compressed copy --")
    base = photo_like(56)
    _, enc = cv2.imencode(".jpg", cv2.cvtColor(base, cv2.COLOR_RGB2BGR),
                          [cv2.IMWRITE_JPEG_QUALITY, 60])
    recompressed = cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB)
    r = mod.analyze(recompressed, original=base)
    ref = r["signals"]["reference"]
    print("class:", r["classification"], "| changed_area:", ref["changed_area_fraction"],
          "| region_ai_likeness:", ref["region_ai_likeness"],
          "| attribution:", ref["edit_ai_attribution"])


# ---------------------- 5. PERSISTENCE / TRANSFER CHECKS ------------------- #
def eval_persistence(cfg):
    """Checks the Colab -> laptop path: featurize, bundle save/load, portable
    JSON == sklearn, dimension-mismatch guard, training-resolution resize."""
    import os, tempfile
    from ai_detection_module import featurize, save_bundle, load_bundle
    print("\n" + "=" * 72, "\n[5] Model bundle: save -> load -> identical scores\n", "=" * 72)
    c32 = Config(use_deep=False, global_input_size=32)
    imgs = [photo_like(700 + i, 96, 128) for i in range(10)] + \
           [synthetic_like(800 + i, 96, 128) for i in range(10)]
    y = np.array([0] * 10 + [1] * 10)
    X = featurize.global_features_batch(imgs, c32, None, progress=False)
    assert X.shape == (20, featurize.forensic_dim(c32)), X.shape
    one = featurize.global_features(imgs[0], c32, None)
    assert np.allclose(one, X[0]), "single vs batch features differ"
    clf = AILikenessClassifier(); clf.train(X, y, verbose=False)
    with tempfile.TemporaryDirectory() as d:
        save_bundle(d, clf, c32, threshold=0.5, uses_deep=False, deep_dim=0,
                    data={"dataset": "synthetic selftest"})
        clf2, cfg2, card = load_bundle(d)
        assert cfg2.global_input_size == 32 and cfg2.use_deep is False
        same = np.allclose(clf.predict_batch(X), clf2.predict_batch(X), atol=1e-6)
        print("portable JSON scores == sklearn scores:", same); assert same
        print("files:", sorted(os.listdir(d)))
    try:
        clf2.predict_batch(np.zeros((1, X.shape[1] + 896), np.float32))
        raise AssertionError("dimension mismatch not caught")
    except ValueError:
        print("feature-dimension mismatch is rejected: True")
    r = AIDetectionModule(cfg=cfg2, classifier=clf2).analyze(photo_like(3))
    print("pipeline with loaded bundle -> class:", r["classification"],
          "| feature_dim:", r["signals"]["global"]["feature_dim"])


# ---------------------- 6. PIXEL / PATCH LABEL SEMANTICS -------------------- #
def eval_labels(cfg):
    """Phase-2 labelling rules: out-of-mask pixels are authentic ONLY for spliced /
    non-AI edits; for fully regenerated inpainting they are AI_REGENERATED."""
    from ai_detection_module import labels as L
    print("\n" + "=" * 72, "\n[6] Pixel/patch labels (spliced vs fully-regenerated vs non-AI)\n", "=" * 72)
    H = W = 256
    mask = np.zeros((H, W), np.uint8); mask[64:160, 80:200] = 255
    geom = (list(range(0, H - 63, 32)), list(range(0, W - 63, 32)), 64)
    expect_out = {"ai_spliced": L.AUTHENTIC, "ai_regenerated": L.AI_REGENERATED,
                  "non_ai": L.AUTHENTIC, "fully_ai": L.AI_GENERATED, "authentic": L.AUTHENTIC}
    expect_in = {"ai_spliced": L.AI_GENERATED, "ai_regenerated": L.AI_GENERATED,
                 "non_ai": L.NON_AI_EDIT, "fully_ai": L.AI_GENERATED, "authentic": L.AUTHENTIC}
    for kind in expect_out:
        lab = L.pixel_label_map((H, W), kind, None if kind in ("authentic", "fully_ai") else mask)
        assert lab[0, 0] == expect_out[kind], (kind, lab[0, 0])
        assert lab[110, 140] == expect_in[kind], (kind, lab[110, 140])
        y = L.hard_patch_labels(*L.patch_class_fractions(lab, geom))
        print(f"  {kind:15s} image class {L.image_class(kind):22s} corner px {lab[0, 0]:3d} "
              f"centre px {lab[110, 140]:3d} | patch labels {dict(zip(*np.unique(y, return_counts=True)))}")
    lab = L.pixel_label_map((H, W), "ai_spliced", mask)
    assert lab[64, 140] == L.IGNORE and lab[66, 140] == L.IGNORE, "boundary band must be ignored"
    for bad in [lambda: L.pixel_label_map((H, W), "spliced", mask),
                lambda: L.pixel_label_map((H, W), "ai_spliced", mask[:100]),
                lambda: pc.patch_labels_from_mask(photo_like(1, H, W), mask, cfg),
                lambda: pc.patch_labels_from_mask(photo_like(1, H, W), mask, cfg, edit_kind="ai_regenerated")]:
        try:
            bad(); raise AssertionError("expected ValueError")
        except ValueError:
            pass
    print("  boundary band ignored; unknown edit kind, size mismatch, missing edit_kind and "
          "binary labels for regenerated images are all rejected: True")


def main():
    # forensic-only: the synthetic models below are trained on forensic features,
    # and the self-test must not depend on torch / model downloads
    cfg = Config(use_deep=False)
    clf = eval_global(cfg)
    pclf = eval_patch(cfg)
    eval_pipeline(cfg, clf, pclf)
    eval_persistence(cfg)
    eval_labels(cfg)
    print("\n(Synthetic data: proves the code paths and metrics; NOT a real-data result.)")


if __name__ == "__main__":
    main()
