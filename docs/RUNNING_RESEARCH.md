# Running and reproducing the research

This guide describes what a new researcher can run from a clean clone of the
public repository and what needs separately approved research artifacts.

## What is available from the clone

| Goal | Available from a fresh clone? | Notes |
|---|---|---|
| Verify the detection module's basic pipeline | Yes | Synthetic-only self-test; not an accuracy result |
| Run Phase 2 unit tests | No | The model-only branch omits the Phase 2 data-engineering package and frozen resources |
| Read the reported findings | Yes | Start with the CIFAKE verification report and its limitations below |
| Retrain/evaluate the CIFAKE baseline | Partially | Notebook is included; CIFAKE data must be obtained separately. Trained weights are not included |
| Re-run complete Phase 2 experiments | No | Requires research datasets, prior run outputs, and generated manifests not included here |

## Local setup and checks

Python 3.11 is used by the core requirements. From a terminal:

```powershell
git clone https://github.com/thanoo120/research.git
cd research
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ai_detection_module.selftest
```

On macOS or Linux, use the equivalent commands:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ai_detection_module.selftest
.venv/bin/python tools/test_phase2.py
```

The self-test trains and evaluates on synthetic images. Its scores only verify
that the code path works; they must not be reported as research performance.
The Phase 2 unit tests are not included in this model-only branch. Their
research data-engineering package and frozen resources are maintained
separately; running the synthetic self-test does not reproduce Phase 2 results.

For local CPU inference using CLIP and DINOv2 features, install the optional
dependencies with `python -m pip install -r requirements-deep-cpu.txt`. This
downloads PyTorch/Transformers; the first model use also requires network access
to the public model repositories. The standard self-test does not need these
downloads.

## Reproducing the CIFAKE baseline

The notebook [`ai_detection_module/Train_AI_Detector_Colab.ipynb`](../ai_detection_module/Train_AI_Detector_Colab.ipynb)
contains the CIFAKE training and evaluation workflow. Obtain CIFAKE from its
approved source and follow the notebook's data setup. The trained model weights
are deliberately not in this repository. The reported CIFAKE result and its
out-of-distribution limitation are documented in
[`reports/VERIFICATION_cifake_v1.md`](../reports/VERIFICATION_cifake_v1.md):
the in-distribution AUC was 0.9956, while the SuSy sample false-positive rate
was 93.7%. Do not interpret the CIFAKE score as evidence of general-purpose
AI-image detection.

## Phase 2 reproducibility

This model-focused branch does not include the Phase 2 experiment reports,
datasets, prior run outputs, or generated resource manifests. Consequently,
the Phase 2 experiments cannot be reproduced from this branch alone. Some
original Colab packages include unreviewed manifests and protected test
identifiers; do not upload or redistribute those packages. The repository's
`.gitignore` excludes local research data and generated resources to reduce
accidental publication; it is not a substitute for reviewing staged files
before committing.

To attempt a full reproduction, first obtain the necessary inputs through an
authorized channel and confirm their data-use terms and the held-out-test
protocol with the research owner. Do not reconstruct or publish a protected
test split from results or reports.
