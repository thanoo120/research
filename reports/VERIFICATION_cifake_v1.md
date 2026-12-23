# CIFAKE v1: local verification report (2026-11-19)

Model: `models/cifake_v1/` (from `D:\Downloads\aawf_trained_cifake_v1.zip`, 831,480 bytes, zip CRC OK).
**No retraining and no threshold changes.** All thresholds are the model-card values
(deep 0.308373, forensic 0.801701). Laptop: CPU, Python 3.11.9, scikit-learn 1.9.1, torch 2.15 CPU,
transformers 5.23. Colab: Python 3.13, scikit-learn 1.6.1, transformers 5.22.1.

## 1. Bundle verification (`tools/verify_bundle.py`): PASSED
| Check | Deep | Forensic |
|---|---|---|
| Card / weights / config consistency (feature dim 938 = 42 + 896; 42 forensic) | pass | pass |
| Threshold = card = val/test metric records = Colab-reported value | 0.3084 pass | 0.8017 pass |
| Stored metrics consistent with their confusion matrices | pass (4 records) | pass |
| Portable JSON weights == Colab sklearn pickle (max abs diff) | 4.9e-7 | 5.5e-7 |
| Manifest files found locally / ids disjoint across splits / labels match folders | pass | pass |
| No test image pixel-identical to a train/val image; no train-val identity | pass | pass |
| Re-score 1,000 official-test images on the laptop vs Colab | AUC 0.9976 vs 0.9956; FPR 0.040 vs 0.047; recall 0.988 vs 0.980 (all within 4 SE) | AUC 0.9365 vs 0.9327 |
| Summary | 26 pass / 0 fail | 24 pass / 0 fail |

Leakage detail: 146 within-train duplicates and 155 test-train duplicates were removed on Colab.
The 223 test images that have a twin in the *unsampled* part of the official train split were
never used in training (155 + 223 = 378, matching the full-dataset analysis). 1,748 test images
were flagged as CLIP near-duplicates (cos ≥ 0.97); excluding them gives AUC 0.9951.
Limitation: the re-score is a statistical comparison (1,000 images). Per-image Colab scores were
not saved, so this is not a bit-exact check.

## 2. Degradation and preprocessing probe (`tools/probe_preprocessing.py`, deep model)
400 CIFAKE official-test images (200 per class), card threshold 0.3084:

| Condition | AUC | Accuracy | TPR (AI caught) | FPR | Mean P(AI): real / AI |
|---|---|---|---|---|---|
| clean | 0.997 | 0.980 | 0.995 | 0.035 | 0.037 / 0.969 |
| blur σ 0.5 | 0.993 | 0.917 | 0.855 | 0.020 | 0.014 / 0.796 |
| blur σ 0.8 | 0.958 | 0.642 | 0.295 | 0.010 | 0.007 / 0.248 |
| blur σ 1.2 | 0.848 | 0.625 | 0.265 | 0.015 | 0.016 / 0.234 |
| resize ×0.9 | 0.977 | 0.863 | 0.755 | 0.030 | 0.024 / 0.661 |
| resize ×0.5 | 0.911 | 0.598 | 0.200 | 0.005 | 0.005 / 0.162 |
| JPEG q50 | 0.993 | 0.958 | 0.965 | 0.050 | 0.048 / 0.933 |
| JPEG q30 | 0.981 | 0.892 | 0.815 | 0.030 | 0.028 / 0.736 |
| ×8 upscale → 32 via area (default) | 0.995 | 0.948 | 0.915 | 0.020 | 0.016 / 0.852 |
| … via bicubic | 0.997 | 0.980 | 0.995 | 0.035 | 0.038 / 0.970 |
| … via nearest | 0.994 | 0.900 | 0.810 | 0.010 | 0.010 / 0.724 |

**Findings**
* Under mild degradation the **ranking survives but the scores move**. At blur σ 0.8 the AUC is
  still 0.958 while TPR falls to 0.30, because AI scores drop (0.97 → 0.25) and real scores barely
  move. Only stronger blur (σ 1.2: AUC 0.85) and a 0.5× resize (0.91) remove real signal.
* The model is very fragile: a 10 % resize already costs 24 points of TPR.
* The choice of downscaling method alone moves AI recall from 0.81 (nearest) to 0.995 (bicubic)
  on in-distribution content.
* Colab robustness on 2,000 images agrees: blur k3 AUC 0.947 / TPR 0.21; resize 0.5 AUC 0.903 /
  TPR 0.15. The forensic model drops to AUC 0.57-0.61, so its signal is genuinely destroyed.

## 3. New real and AI images: out-of-distribution test (kept separate from CIFAKE)
Data: a seeded sample of the **SuSy test split** ([HPAI-BSC/SuSy-Dataset](https://huggingface.co/datasets/HPAI-BSC/SuSy-Dataset)),
fetched with `tools/fetch_susy_sample.py` into `data/external/susy_test/`. It has **300 real** COCO
photos (JPEG, median 640x478) and **300 AI** images, 60 each from DALL-E 3, DiffusionDB (SD 1.x),
Midjourney images (v5/v6), Midjourney TTI and realistic SDXL (median 1024 px, mostly PNG).
Pre-registered primary setting: training-default preprocessing and the card threshold.

| Model (primary setting) | AUC [95 % bootstrap CI] | Accuracy | Precision | Recall | F1 | FPR | Confusion matrix |
|---|---|---|---|---|---|---|---|
| Deep | **0.717** [0.675, 0.755] | 0.525 | 0.513 | 0.987 | 0.675 | **0.937** | [[19, 281], [4, 296]] |
| Forensic | 0.560 [0.512, 0.605] | 0.503 | 0.502 | 0.847 | 0.630 | 0.840 | [[48, 252], [46, 254]] |

Deep model per generator: AUC vs. all real images is 0.75 for DALL-E 3, 0.76 for DiffusionDB,
0.70 for Midjourney images, 0.79 for Midjourney TTI and 0.59 for realistic SDXL; TPR is 0.97-1.00
for every generator.
Diagnostics (not tuned results): bicubic resizing gives FPR 0.983; centre-crop gives FPR 0.940; area
resizing + JPEG q75 lowers FPR to 0.380 but TPR falls to 0.620 (accuracy 0.620, AUC 0.669).

**Why it fails:** median 32x32 sharpness (Laplacian variance) is 2,146 for CIFAKE real and 3,403 for
CIFAKE AI, but **4,189 for real COCO photos after area-downscaling** (and 3,710 for SuSy AI images).
Modern photos downscaled to 32x32 are sharper than CIFAKE's AI class, so the learned "sharp =
AI" cue flags almost every real photo. This is the mirror image of the blur failure, and it
confirms the review's hypothesis.

## 4. Verified conclusions and limitations
1. The bundle is intact, consistent and reproducible on the laptop. Its CIFAKE test metrics
   (AUC 0.9956, FPR 4.7 % at threshold 0.3084) are confirmed.
2. **The CIFAKE v1 models are not usable as general AI-image detectors.** On real-world images the
   deep model flags 94 % of real photos (AUC 0.72); the forensic model is near chance (AUC 0.56).
   They must not be used in AAWF decisions; at most they can serve as a CIFAKE baseline.
3. The main learned cue is 32x32 sharpness / high-frequency energy, a dataset-construction cue.
   This explains both the blur/resize collapse (AI images become smooth, so they are called real)
   and the OOD false positives (modern photos are sharp, so they are called AI).
4. The deep features keep some transferable ranking signal (AUC 0.72), which a native-resolution
   design could exploit.
5. Limitations of this verification: the OOD sample is 600 images, and real photos and AI images
   differ in source format and size (JPEG 640 px vs. mostly PNG 1024 px); the 32x32 downscale
   removes most but not all of that. No user-supplied photos were tested yet. The `area + jpeg75`
   diagnostic is not a fix: choosing it after seeing these results would be tuning on the test set.

## Files
`reports/verify_cifake_v1_{deep,forensic}.txt`, `reports/verify_cifake_v1_*_scores.csv`,
`reports/probe_cifake_v1_deep.{txt,csv}`, `reports/external_susy_test_cifake_v1_{deep,forensic}{.json,_scores.csv}`,
`reports/external_susy_test_forensic.txt`, `reports/external_susy_test_deep.txt`, `data/external/susy_test/manifest.csv`.
