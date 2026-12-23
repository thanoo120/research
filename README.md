# AI-Generated / AI-Modified Image Detection Module (Stage 0 for AAWF)

Detects whether a suspicious image was **created** or **modified** by generative
AI, and emits an **AAWF-ready JSON** record. Runs before AAWF ownership
verification.

## Status: tested here vs. written for Colab

| Component | Status |
|---|---|
| Honest untrained handling (null score, explicit status) | **tested (CPU)** |
| Full metric suite: acc / precision / recall / F1 / ROC-AUC / confusion / FPR | **tested (CPU, synthetic)** |
| Global classifier train / save / load / predict + leakage-safe CV | **tested (CPU, synthetic)** |
| Patch AI-edit classifier train / predict grid / region attribution | **tested (CPU, synthetic)** |
| Blind vs. reference-aware analysis, AAWF JSON (schema 0.2) | **tested (CPU)** |
| CLIP + DINOv2 deep features (batched) | **tested (local CPU, transformers 5.x)**; GPU on Colab |
| CIFAKE v1 training and evaluation (weights not included) | **completed; AUC 0.9956 in-distribution, but 93.7% false-positive rate on the SuSy OOD sample** |
| Portable model bundle (Colab -> laptop) + local inference CLI | **tested (CPU)** |
| Robustness (JPEG/resize/blur) + unseen-generator scaffold | **written (notebook)** |

The synthetic self-test numbers are produced by **real computation** but on
synthetic images that are trivially separable, so they are a **machinery check,
not a detection result**. CIFAKE results are benchmark-specific and do not
generalize to real-world photos; see
[`reports/VERIFICATION_cifake_v1.md`](reports/VERIFICATION_cifake_v1.md).

## Start here: setup and reproducibility

For a fresh clone, Python setup, runnable checks, and an honest account of what
can and cannot be reproduced from this public repository, see
[`docs/RUNNING_RESEARCH.md`](docs/RUNNING_RESEARCH.md). The synthetic self-test
runs from the clone; complete Phase 2 experiments need separately approved
datasets and generated resources that are not published.

## Run the self-test (CPU, no downloads)
```bash
.venv\Scripts\python.exe -m ai_detection_module.selftest
```
Trains + evaluates the global and patch classifiers on synthetic data and tests
blind vs. reference-aware analysis, printing the full metric suite.

## First deliverable: the Colab notebook
`ai_detection_module/Train_AI_Detector_Colab.ipynb` — on a T4 it installs deps, verifies CLIP+DINOv2,
loads CIFAKE, extracts features, splits train/val/test, trains the global
detector, reports measured metrics + confusion matrix + FPR, selects a threshold
for a target FPR (on val), **saves/reloads/re-tests** a portable model bundle, runs
JPEG/resize/blur robustness, and scaffolds the GenImage unseen-generator test.
The notebook contains its run instructions; Phase 2 guides are under `docs/`.
The notebook is generated from `tools/build_notebook.py`; edit that, not the `.ipynb`.

## Second deliverable: the patch-level AI-edit classifier
`ai_detection_module/patch_classifier.py` — `PatchAIClassifier` trains on patches labelled from an
edit mask (AI-edited vs. authentic), grouped by source image (leakage-safe), and
returns a calibrated per-patch AI-likeness grid. The pipeline uses it to (a)
produce a calibrated heatmap and (b) attribute a reference change region to
`likely_ai` vs. `likely_non_ai` — the thing v1 could not do.

## Files
- `ai_detection_module/config.py` — thresholds and model knobs.
- `ai_detection_module/features_forensic.py` — global vector + per-patch feature matrix.
- `ai_detection_module/features_deep.py` — CLIP + DINOv2 global (batched) and per-patch.
- `ai_detection_module/featurize.py` — the ONE global-feature function used by training and inference.
- `ai_detection_module/model_io.py` — save/load model bundle (portable JSON weights + model_card.json).
- `ai_detection_module/predict_local.py` — CLI: score / evaluate new images locally with a trained bundle.
- `ai_detection_module/alignment.py` — align suspect→original, change map.
- `ai_detection_module/heatmap.py` — blend cues → heatmap + suspect area.
- `ai_detection_module/classifier.py` — global AI-likeness classifier (honest untrained status).
- `ai_detection_module/patch_classifier.py` — trained patch-level AI-edit classifier.
- `ai_detection_module/metrics.py` — measured metric suite.
- `ai_detection_module/pipeline.py` — `AIDetectionModule.analyze()` → AAWF JSON.
- `ai_detection_module/selftest.py` — CPU self-test (trains/evaluates on synthetic data).
- `ai_detection_module/Train_AI_Detector_Colab.ipynb` — the real-data training notebook.

## AAWF JSON (schema 0.2) — accurate score meanings
```json
{
  "classification": "authentic | fully_ai_generated | partially_ai_modified | uncertain",
  "ai_likeness": 0.0-1.0 or null,          // P(fully AI); null if global model untrained
  "model_status": {"global": "...", "patch": "...", "deep_features": "..."},
  "signals": {"global": {...}, "patch": {...}, "reference": {...}, "forensic_heatmap": {...}},
  "aawf": {"ai_edit_score": 0.0-1.0 or null,
           "region_ai_edit_score": 0.0-1.0 or null,
           "localized_change": true|false,
           "attack_type_hint": "generative_ai_edit | localized_edit_unattributed | none"}
}
```
`null` is a real state (untrained / not applicable), never a stand-in for a score.

## Research status

The CIFAKE v1 model is an in-distribution baseline, not a general-purpose
detector. Its high CIFAKE score does not transfer to held-out SuSy photos; the
evaluation and limitations are documented in
[`reports/VERIFICATION_cifake_v1.md`](reports/VERIFICATION_cifake_v1.md).

## Data availability

Raw datasets, model weights, caches, and license- or restriction-unreviewed
experiment manifests are intentionally excluded. Some Phase 2 data-engineering
tools require those inputs; obtain them only from approved sources and verify
their terms before use or redistribution. Historical experiment runbooks may
refer to local packages and data stores that are not part of this clone; check
the availability notes in [`docs/RUNNING_RESEARCH.md`](docs/RUNNING_RESEARCH.md)
before following them.

## Research constraints (enforced in code)
- Outputs are indicators, never proof of AI origin.
- A localized change is attributed to AI only by the trained patch classifier.
- No accuracy number is hard-coded; metrics come only from real y_true/y_pred.
- CV is leakage-safe by construction (StratifiedGroupKFold by source/generator).
