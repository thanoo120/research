"""Generates ai_detection_module/Train_AI_Detector_Colab.ipynb.

Edit the cells here, then run:  .venv\\Scripts\\python.exe tools\\build_notebook.py
"""
import json
import pathlib

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


# --------------------------------------------------------------------------- #
md(r"""
# Stage 0: AI-generated image detector, real-data training (Colab T4)

Trains and evaluates the **global AI-image detector** of `ai_detection_module` on **CIFAKE**
(real CIFAR-10 photos vs. Stable Diffusion 1.4 images, 32x32), then saves a model bundle you can
run on your Windows laptop.

**What the numbers here mean (read before reporting them)**
* The local self-test numbers are on synthetic images and must **never** be reported as detection
  accuracy. The CIFAKE baseline achieved AUC 0.9956 in-distribution, but its false-positive rate
  was 93.7% on the held-out SuSy photo sample; it is not a general-purpose detector.
* CIFAKE has **one generator** (SD 1.4) at **32x32**. The test metrics are *in-distribution*:
  same generator, same resolution, same source dataset. They do **not** show that the detector
  works on other generators, on high-resolution photos, or after social-media processing.
  Cross-generator claims need GenImage (scaffold at the end).

**Before running:** `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`.
""")

md("## 0. Runtime check (GPU must be present)")
code(r"""
import subprocess, sys, platform
print('python', platform.python_version())
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'],
                     capture_output=True, text=True).stdout or 'nvidia-smi: no GPU')
import torch
assert torch.cuda.is_available(), ('No GPU. Runtime > Change runtime type > T4 GPU, '
                                   'then Runtime > Restart and run all.')
print('torch', torch.__version__, '| CUDA device:', torch.cuda.get_device_name(0))
""")

md(r"""
## 1. Dependencies
Colab already ships a **CUDA build of PyTorch**, `transformers`, scikit-learn, scikit-image, OpenCV
and Pillow. Re-installing `torch` with pip can replace the CUDA build with a mismatched one, so this
cell only installs what is missing (`kagglehub` to download CIFAKE from its original source) and
prints the versions that are recorded in the model card.
""")
code(r"""
!pip -q install -U kagglehub
import importlib
for m in ['torch', 'transformers', 'sklearn', 'skimage', 'cv2', 'PIL',
          'numpy', 'joblib', 'kagglehub', 'tqdm', 'matplotlib']:
    try:
        print(f'{m:13s}', importlib.import_module(m).__version__)
    except Exception as e:
        raise SystemExit(f'missing dependency {m}: {e}  ->  run: !pip install {m}')
""")

md(r"""
## 2. Load the public model source
This cell clones the model source from the repository's `main` branch. CIFAKE itself is obtained
separately in the data setup section below; trained weights and research datasets are not included.
""")
code(r"""
import os, sys, subprocess, shutil, zipfile
REPO = '/content/research'
shutil.rmtree(REPO, ignore_errors=True)
subprocess.run(['git', 'clone', '--depth', '1',
                'https://github.com/thanoo120/research.git', REPO], check=True)
os.chdir(REPO)
sys.path.insert(0, REPO)
need = ['__init__.py', 'featurize.py', 'model_io.py', 'features_deep.py', 'classifier.py',
        'metrics.py', 'pipeline.py', 'config.py']
missing = [f for f in need if not os.path.exists(os.path.join(REPO, 'ai_detection_module', f))]
assert not missing, f'model source incomplete (missing {missing})'
for k in [k for k in sys.modules if k.startswith('ai_detection_module')]:
    del sys.modules[k]
import ai_detection_module as adm
print('model source ready:', REPO)
""")

md(r"""
## 3. Run settings
`N_TRAIN_PER_CLASS` is sampled at random (seeded) from CIFAKE's official **train** split; 15 % of it
becomes the validation set. The official **test** split (10,000 per class) is used **only** for the
final evaluation. With 20,000 per class the run takes about 15-25 minutes on a T4. Use `50000` for the
full training set.
""")
code(r"""
RUN_NAME          = 'cifake_v1'
N_TRAIN_PER_CLASS = 20000     # from the official train split (max 50000)
N_TEST_PER_CLASS  = None      # None -> whole official test split (10000 per class)
VAL_FRACTION      = 0.15      # carved from the train sample only
TARGET_FPR        = 0.05      # operating point chosen on VAL: real images wrongly flagged as AI
SEED              = 0
INPUT_SIZE        = 32        # CIFAKE resolution; recorded in the model card for inference
NEARDUP_COS       = 0.97      # CLIP cosine above which a test image is a near-duplicate of a train image
OUT_DIR           = f'/content/outputs/{RUN_NAME}'
os.makedirs(OUT_DIR, exist_ok=True)
import numpy as np, random
np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)
""")

md(r"""
## 4. Load and verify CLIP + DINOv2
This must show `device: cuda`, a 896-dim embedding (CLIP 512 + DINOv2 384), unit-norm halves, and
batch == single-image results. Otherwise the run stops.
""")
code(r"""
from ai_detection_module import Config, DeepFeatureExtractor, featurize
cfg = Config(use_deep=True, global_input_size=INPUT_SIZE, deep_batch_size=256)
deep = DeepFeatureExtractor(cfg)
if not deep.available:
    raise RuntimeError('CLIP/DINOv2 did not load: ' + getattr(deep, 'reason', '?'))
print('models :', cfg.clip_model, '+', cfg.dino_model, '| device:', deep.device)
assert deep.device == 'cuda', 'deep models are not on the GPU'
_t = [np.random.default_rng(i).integers(0, 255, (32, 32, 3), dtype=np.uint8) for i in range(4)]
B = deep.global_embedding_batch(_t)
S = np.stack([deep.global_embedding(x) for x in _t])
DEEP_DIM = B.shape[1]
print('embedding dim:', DEEP_DIM, '| norms:', np.linalg.norm(B[0, :512]).round(4),
      np.linalg.norm(B[0, 512:]).round(4), '| batch-vs-single max diff:', float(np.abs(B - S).max()))
assert DEEP_DIM == 896 and np.abs(B - S).max() < 1e-3
FOR_DIM = featurize.forensic_dim(cfg)
print('forensic dim:', FOR_DIM, '-> total feature dim:', FOR_DIM + DEEP_DIM)
""")

md(r"""
## 5. Download CIFAKE from its original source
The primary source is the authors' Kaggle release, `birdy654/cifake-real-and-ai-generated-synthetic-images`
(Bird & Lotfi, IEEE Access 2024), downloaded with `kagglehub`. Public datasets normally need no
login. If Kaggle asks for credentials, add a Colab secret named `KAGGLE_API_TOKEN`. The cell finds
the `train|test / REAL|FAKE` folders itself and checks the counts.

The Hugging Face mirror (`yanbax/CIFAKE_autotrain_compatible`) is only a **fallback**. It contains the
train images only, so with the mirror the test set is a random hold-out, and the model card records that.
""")
code(r"""
import glob
from PIL import Image
IMG_EXT = ('.jpg', '.jpeg', '.png')
SOURCE = None
try:
    import kagglehub
    root = kagglehub.dataset_download('birdy654/cifake-real-and-ai-generated-synthetic-images')
    files_by = {}
    for dirpath, dirnames, fnames in os.walk(root):
        cls = os.path.basename(dirpath).lower()
        split = os.path.basename(os.path.dirname(dirpath)).lower()
        if cls in ('real', 'fake') and split in ('train', 'test'):
            fs = sorted(os.path.join(dirpath, f) for f in fnames if f.lower().endswith(IMG_EXT))
            files_by.setdefault((split, cls), []).extend(fs)
    for k in sorted(files_by):
        print(f'{k[0]:5s} {k[1]:4s}: {len(files_by[k]):6d} files   e.g. {files_by[k][0][len(root):]}')
    assert set(files_by) == {('train','real'),('train','fake'),('test','real'),('test','fake')}, files_by.keys()
    SOURCE = 'kaggle:birdy654/cifake-real-and-ai-generated-synthetic-images (official train/test split)'
except Exception as e:
    print('Kaggle download failed ->', type(e).__name__, e)
    print('Falling back to the Hugging Face mirror (train only; random test hold-out).')
    SOURCE = 'hf:yanbax/CIFAKE_autotrain_compatible (no official test split; random hold-out)'
print('SOURCE =', SOURCE)
""")

md(r"""
## 6. Sample, load and split, with leakage checks
* Label convention: **1 = AI (FAKE), 0 = real (REAL)**. It is taken from the folder names (Kaggle) or from the
  label *names* (HF), never from an assumed integer order.
* **train / val** come from the official train split and **test** from the official test split, so the
  splits are disjoint by construction.
* **Exact duplicates**: pixel hashes are compared across splits. Test images that are identical to a
  train or val image are removed. Identical images carrying both labels are reported as label noise.
* The split manifest (`split_manifest.csv`) records every file and its split, for reproducibility.
""")
code(r"""
import hashlib, csv
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(SEED)

def load_rgb(p):
    return np.asarray(Image.open(p).convert('RGB'))

def sample(lst, n):
    if n is None or n >= len(lst):
        return list(lst)
    return [lst[i] for i in sorted(rng.choice(len(lst), n, replace=False))]

if SOURCE.startswith('kaggle'):
    pool = {}
    for split, n in (('train', N_TRAIN_PER_CLASS), ('test', N_TEST_PER_CLASS)):
        for cls, lab in (('real', 0), ('fake', 1)):
            for p in sample(files_by[(split, cls)], n):
                pool.setdefault(split, []).append((p, lab))
    def load_split(rows):
        with ThreadPoolExecutor(8) as ex:
            ims = list(tqdm(ex.map(load_rgb, [p for p, _ in rows]), total=len(rows), desc='load'))
        return ims, np.array([l for _, l in rows]), [p for p, _ in rows]
    tr_imgs, tr_y, tr_ids = load_split(pool['train'])
    te_imgs, te_y, te_ids = load_split(pool['test'])
else:
    from datasets import load_dataset
    ds = load_dataset('yanbax/CIFAKE_autotrain_compatible', split='train')
    names = [n.lower() for n in ds.features['label'].names]
    print('label names:', names)
    fake_id = next(i for i, n in enumerate(names) if 'fake' in n)
    real_id = next(i for i, n in enumerate(names) if 'real' in n)
    labs = np.array(ds['label'])
    n_each = N_TRAIN_PER_CLASS + (N_TEST_PER_CLASS or 10000)
    sel = sample(list(np.where(labs == real_id)[0]), n_each) + sample(list(np.where(labs == fake_id)[0]), n_each)
    y_all = np.array([1 if labs[i] == fake_id else 0 for i in sel])
    i_tr, i_te = train_test_split(np.arange(len(sel)), test_size=(N_TEST_PER_CLASS or 10000) * 2 / len(sel),
                                  stratify=y_all, random_state=SEED)
    get = lambda ii: ([np.asarray(ds[int(sel[i])]['image'].convert('RGB')) for i in ii],
                      y_all[ii], [f'hf_idx_{sel[i]}' for i in ii])
    tr_imgs, tr_y, tr_ids = get(i_tr)
    te_imgs, te_y, te_ids = get(i_te)

sizes = {im.shape for im in tr_imgs[:2000] + te_imgs[:2000]}
print('image shapes seen:', sizes)

# ---- exact-duplicate leakage check ----
h = lambda im: hashlib.md5(np.ascontiguousarray(im).tobytes()).hexdigest()
tr_hash = [h(im) for im in tr_imgs]; te_hash = [h(im) for im in te_imgs]
lab_by_hash = {}
for hh, l in zip(tr_hash + te_hash, list(tr_y) + list(te_y)):
    lab_by_hash.setdefault(hh, set()).add(int(l))
conflict = sum(1 for v in lab_by_hash.values() if len(v) > 1)
dup_within_train = len(tr_hash) - len(set(tr_hash))
tr_set = set(tr_hash)
te_keep = np.array([hh not in tr_set for hh in te_hash])
print(f'exact duplicates within train sample : {dup_within_train}')
print(f'test images identical to a train image: {int((~te_keep).sum())}  -> removed from test')
print(f'identical images with BOTH labels     : {conflict}  (label noise)')
te_imgs = [im for im, k in zip(te_imgs, te_keep) if k]; te_y = te_y[te_keep]
te_ids = [i for i, k in zip(te_ids, te_keep) if k]

# drop within-train duplicates so the same pixels cannot sit in both train and val
seen, keep = set(), []
for i, hh in enumerate(tr_hash):
    keep.append(hh not in seen); seen.add(hh)
keep = np.array(keep)
tr_imgs = [im for im, k in zip(tr_imgs, keep) if k]; tr_y = tr_y[keep]
tr_ids = [i for i, k in zip(tr_ids, keep) if k]

# ---- train / val split (from the train pool only) ----
idx = np.arange(len(tr_y))
i_fit, i_val = train_test_split(idx, test_size=VAL_FRACTION, stratify=tr_y, random_state=SEED)
SPLITS = {'train': i_fit, 'val': i_val}
for name, ii in SPLITS.items():
    print(f'{name:5s}: {len(ii):6d}  (AI {int(tr_y[ii].sum())}, real {int((tr_y[ii]==0).sum())})')
print(f'test : {len(te_y):6d}  (AI {int(te_y.sum())}, real {int((te_y==0).sum())})')

with open(f'{OUT_DIR}/split_manifest.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['split', 'label', 'id'])
    for name, ii in SPLITS.items():
        for i in ii: w.writerow([name, int(tr_y[i]), tr_ids[i]])
    for l, i in zip(te_y, te_ids): w.writerow(['test', int(l), i])
LEAKAGE = {'exact_dup_within_train_removed': int(dup_within_train),
           'test_exact_dup_of_train_removed': int((~te_keep).sum()),
           'identical_images_with_both_labels': int(conflict)}
""")

md(r"""
## 7. Extract features (forensic 42-d + CLIP 512-d + DINOv2 384-d)
This uses the same `featurize.global_features_batch` function that local inference uses, so training
and inference features are computed identically. The deep features run in GPU batches. The results
are cached to `features.npz` in the Colab runtime, so a re-run skips this step while that runtime
remains active.
""")
code(r"""
cache = f'{OUT_DIR}/features.npz'
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    assert list(z['tr_ids']) == tr_ids and list(z['te_ids']) == te_ids, 'cache is from a different sample'
    X_trpool, X_te = z['X_trpool'], z['X_te']; print('loaded cached features')
else:
    X_trpool = featurize.global_features_batch(tr_imgs, cfg, deep)
    X_te = featurize.global_features_batch(te_imgs, cfg, deep)
    np.savez_compressed(cache, X_trpool=X_trpool, X_te=X_te,
                        tr_ids=np.array(tr_ids), te_ids=np.array(te_ids))
X_tr, y_tr = X_trpool[SPLITS['train']], tr_y[SPLITS['train']]
X_val, y_val = X_trpool[SPLITS['val']], tr_y[SPLITS['val']]
y_te = te_y
print('X_train', X_tr.shape, '| X_val', X_val.shape, '| X_test', X_te.shape)
assert np.isfinite(X_trpool).all() and np.isfinite(X_te).all(), 'non-finite features'
""")

md(r"""
### Near-duplicate check (test vs. train)
The real half of CIFAKE comes from CIFAR-10, which is known to contain near-duplicates across its own
train and test sets. Test images whose CLIP embedding has cosine similarity ≥ `NEARDUP_COS` with any
training image are flagged. Metrics are reported **with and without** them.
""")
code(r"""
C0, C1 = FOR_DIM, FOR_DIM + 512                          # CLIP slice of the feature vector
A = torch.tensor(X_te[:, C0:C1], device='cuda')
Bm = torch.tensor(X_trpool[:, C0:C1], device='cuda')
maxcos = torch.cat([(A[i:i+2048] @ Bm.T).max(1).values for i in range(0, len(A), 2048)]).cpu().numpy()
NEAR = maxcos >= NEARDUP_COS
print(f'test images with a train near-duplicate (cos >= {NEARDUP_COS}): {int(NEAR.sum())} '
      f'({NEAR.mean()*100:.2f}%)  | real: {int(NEAR[y_te==0].sum())}  AI: {int(NEAR[y_te==1].sum())}')
LEAKAGE['test_near_dup_of_train_flagged'] = int(NEAR.sum())
if NEAR.mean() > 0.10:
    print(f'WARNING: {NEAR.mean()*100:.1f}% of test flagged -- NEARDUP_COS={NEARDUP_COS} may be too loose '
          'for this data; inspect a few flagged pairs before trusting the filtered numbers.')
del A, Bm; torch.cuda.empty_cache()
""")

md(r"""
## 8. Train the global classifiers
Two models are trained on the **same splits**:
* **deep**: forensic + CLIP + DINOv2 (938-d). This is the main model.
* **forensic**: forensic features only (42-d). This is the ablation baseline, and it also runs without torch.

The regularisation strength `C` is chosen on **val** ROC-AUC. Test data is not used for any choice.
The scaler is fitted inside the sklearn pipeline on training data only.
""")
code(r"""
from ai_detection_module import AILikenessClassifier, metrics
from sklearn.metrics import roc_auc_score, roc_curve
FEATSETS = {'deep': slice(0, FOR_DIM + DEEP_DIM), 'forensic': slice(0, FOR_DIM)}
MODELS, CHOSEN_C = {}, {}
for name, sl in FEATSETS.items():
    best = None
    for C in [0.01, 0.1, 1.0]:
        m = AILikenessClassifier(); m.train(X_tr[:, sl], y_tr, C=C, verbose=False)
        auc = roc_auc_score(y_val, m.predict_batch(X_val[:, sl]))
        print(f'{name:9s} C={C:<5} val ROC-AUC={auc:.4f}')
        if best is None or auc > best[0]: best = (auc, C, m)
    CHOSEN_C[name] = best[1]; MODELS[name] = best[2]
    MODELS[name].meta.update({'C': best[1], 'val_auc': best[0], 'n_train': int(len(y_tr))})
print('chosen C:', CHOSEN_C)
""")

md(r"""
## 9. Choose the operating threshold on VAL, then measure on TEST
The threshold is the lowest score threshold whose **validation** false-positive rate is at most
`TARGET_FPR`. The test set is evaluated once, at that threshold and at 0.5.
""")
code(r"""
def thr_for_fpr(y, s, target):
    # every distinct val score is a candidate (drop_intermediate=False); predicts AI when score >= thr
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    i = np.where(fpr <= target)[0][-1]              # lowest threshold still meeting the FPR target
    # midpoint to the next-lower score: identical val predictions, but a margin for unseen data
    t = thr[i] if i + 1 >= len(thr) else (thr[i] + thr[i + 1]) / 2
    return float(min(t, 1.0)), float(fpr[i]), float(tpr[i])

RESULTS, THRESH, SCORES = {}, {}, {}
for name, sl in FEATSETS.items():
    m = MODELS[name]
    s_val = m.predict_batch(X_val[:, sl]); s_te = m.predict_batch(X_te[:, sl])
    t, vf, vt = thr_for_fpr(y_val, s_val, TARGET_FPR)
    THRESH[name] = t; SCORES[name] = s_te
    RESULTS[name] = {
        'val_at_threshold': metrics.binary_report(y_val, s_val, threshold=t),
        'test_at_0.5': metrics.binary_report(y_te, s_te, threshold=0.5),
        'test_at_threshold': metrics.binary_report(y_te, s_te, threshold=t),
    }
    keep = ~NEAR
    RESULTS[name]['test_no_neardup_at_threshold'] = (
        metrics.binary_report(y_te[keep], s_te[keep], threshold=t)
        if keep.any() and len(np.unique(y_te[keep])) == 2 else None)
    print('=' * 70, f'\nMODEL: {name}   (threshold {t:.4f} chosen on val: FPR {vf:.4f}, TPR {vt:.4f})')
    print(metrics.pretty(RESULTS[name]['test_at_0.5'], 'CIFAKE official TEST @ 0.5:'))
    print(metrics.pretty(RESULTS[name]['test_at_threshold'], f'CIFAKE official TEST @ val-chosen threshold:'))
    nd = RESULTS[name]['test_no_neardup_at_threshold']
    print(metrics.pretty(nd, 'TEST without near-duplicates:') if nd else
          'TEST without near-duplicates: n/a (filtered set empty or single-class)')
""")

code(r"""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for name in FEATSETS:
    f, t, _ = roc_curve(y_te, SCORES[name])
    ax[0].plot(f, t, label=f"{name} (AUC {RESULTS[name]['test_at_threshold']['roc_auc']:.4f})")
ax[0].plot([0, 1], [0, 1], ':', c='gray'); ax[0].axvline(TARGET_FPR, ls='--', c='gray', lw=.8)
ax[0].set(xlabel='false-positive rate (real flagged as AI)', ylabel='true-positive rate',
          title='ROC: CIFAKE official test'); ax[0].legend()
for k, name in enumerate(FEATSETS, start=1):
    cm = RESULTS[name]['test_at_threshold']['confusion_matrix']
    M = np.array([[cm['tn'], cm['fp']], [cm['fn'], cm['tp']]])
    ax[k].imshow(M, cmap='Blues')
    for (r, c), v in np.ndenumerate(M):
        ax[k].text(c, r, f'{v}', ha='center', va='center', color='black', fontsize=13)
    ax[k].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['pred real', 'pred AI'],
              yticklabels=['true real', 'true AI'], title=f'{name} @ thr {THRESH[name]:.3f}')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/test_roc_confusion.png', dpi=130); plt.show()
""")

md(r"""
### Shortcut sanity check
If a trivial property separates the classes (for example JPEG file size), a classifier can learn that
property instead of AI artefacts. This cell reports the test ROC-AUC of **file size alone** and of
**mean colour alone**. A high value here is a warning about the dataset, not a success.
""")
code(r"""
from sklearn.linear_model import LogisticRegression
mc_tr = np.array([im.reshape(-1, 3).mean(0) for im in tr_imgs])[SPLITS['train']]
mc_te = np.array([im.reshape(-1, 3).mean(0) for im in te_imgs])
lr = LogisticRegression(max_iter=1000).fit(mc_tr, y_tr)
SHORTCUT = {'mean_colour_auc': float(roc_auc_score(y_te, lr.predict_proba(mc_te)[:, 1]))}
if SOURCE.startswith('kaggle'):
    fs_te = np.array([os.path.getsize(p) for p in te_ids])
    a = roc_auc_score(y_te, fs_te); SHORTCUT['file_size_auc'] = float(max(a, 1 - a))
print(SHORTCUT, '(0.5 = no shortcut; close to 1.0 = strong shortcut)')
""")

md(r"""
## 10. Robustness: JPEG / resize / blur
A stratified subset of 2,000 test images is degraded and re-featurised, then evaluated at the
val-chosen threshold. The numbers show how much the detector depends on fragile high-frequency traces.
""")
code(r"""
import cv2
def jpeg(rgb, q):
    _, e = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(e, 1), cv2.COLOR_BGR2RGB)
def resize(rgb, s=0.5):
    h, w = rgb.shape[:2]
    return cv2.resize(cv2.resize(rgb, (max(8, int(w*s)), max(8, int(h*s))), interpolation=cv2.INTER_AREA), (w, h))
def blur(rgb, k=3): return cv2.GaussianBlur(rgb, (k, k), 0)
sub, _ = train_test_split(np.arange(len(y_te)), train_size=min(2000, len(y_te) - 2), stratify=y_te, random_state=SEED)
ROBUST = {}
for tname, fn in [('jpeg_q75', lambda x: jpeg(x, 75)), ('jpeg_q50', lambda x: jpeg(x, 50)),
                  ('resize_0.5', resize), ('blur_k3', blur)]:
    Xd = featurize.global_features_batch([fn(te_imgs[i]) for i in sub], cfg, deep, progress=False)
    for name, sl in FEATSETS.items():
        r = metrics.binary_report(y_te[sub], MODELS[name].predict_batch(Xd[:, sl]), threshold=THRESH[name])
        clean = metrics.binary_report(y_te[sub], SCORES[name][sub], threshold=THRESH[name])
        ROBUST.setdefault(name, {})[tname] = r
        print(f"{name:9s} {tname:10s} AUC {r['roc_auc']:.4f} (clean {clean['roc_auc']:.4f})  "
              f"acc {r['accuracy']:.4f}  FPR {r['false_positive_rate']:.4f}  FNR {r['false_negative_rate']:.4f}")
""")

md(r"""
## 11. Save the model bundles, reload them and re-test
Each bundle contains:
* `global_ai_clf.json`: portable weights. They load on any machine and any scikit-learn version, and need only numpy.
* `global_ai_clf.joblib`: the scikit-learn pickle. It needs the same scikit-learn version to load.
* `model_card.json`: configuration, feature specification, threshold, all metrics, data and leakage report, and library versions.

The cell reloads each bundle exactly as the laptop will and checks that the scores are identical.
""")
code(r"""
from ai_detection_module import save_bundle, load_bundle
import dataclasses
NOTES = [
  'In-distribution result: CIFAKE = CIFAR-10 real vs Stable Diffusion 1.4 fakes, 32x32, single generator.',
  'Not evidence of generalisation to other generators, higher resolutions, or social-media processing.',
  'Threshold chosen on the validation split for target FPR; test split used once for reporting.',
  'Scores are indicators of AI involvement, never proof.']
DATA = {'dataset': 'CIFAKE', 'source': SOURCE, 'seed': SEED, 'input_size': INPUT_SIZE,
        'n_train': int(len(y_tr)), 'n_val': int(len(y_val)), 'n_test': int(len(y_te)),
        'n_train_per_class_sampled': N_TRAIN_PER_CLASS, 'leakage_checks': LEAKAGE,
        'shortcut_checks': SHORTCUT, 'label_convention': '1 = AI (FAKE), 0 = real (REAL)'}
BUNDLES = {}
for name, sl in FEATSETS.items():
    c = dataclasses.replace(cfg, use_deep=(name == 'deep'))
    d = f'{OUT_DIR}/models/{RUN_NAME}_{name}'
    save_bundle(d, MODELS[name], c, threshold=THRESH[name], uses_deep=(name == 'deep'),
                deep_dim=DEEP_DIM if name == 'deep' else 0,
                metrics={**RESULTS[name], 'robustness': ROBUST[name], 'chosen_C': CHOSEN_C[name]},
                data=DATA, notes=NOTES, name=f'{RUN_NAME}_{name}')
    shutil.copy(f'{OUT_DIR}/split_manifest.csv', d)
    clf2, cfg2, card = load_bundle(d)
    same = np.allclose(clf2.predict_batch(X_te[:, sl]), SCORES[name], atol=1e-5)
    print(f'{name:9s} -> {d}  reload identical: {same}  | files: {sorted(os.listdir(d))}')
    assert same
    BUNDLES[name] = d

# end-to-end check through the pipeline with the RELOADED deep bundle on 200 raw test images
from ai_detection_module import AIDetectionModule
clf2, cfg2, _ = load_bundle(BUNDLES['deep'])
mod = AIDetectionModule(cfg=cfg2, classifier=clf2, deep=deep)
s_pipe = np.array([mod.analyze(te_imgs[i])['ai_likeness'] for i in sub[:200]])
print('pipeline.analyze == direct scores:', np.allclose(s_pipe, np.round(SCORES['deep'][sub[:200]], 4), atol=1e-4))
""")

code(r"""
import json
summary = {n: {k: RESULTS[n]['test_at_threshold'][k] for k in
               ['n', 'threshold', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc',
                'false_positive_rate', 'false_negative_rate', 'confusion_matrix']} for n in FEATSETS}
json.dump({'summary_test_at_threshold': summary, 'full': RESULTS, 'robustness': ROBUST,
           'data': DATA}, open(f'{OUT_DIR}/metrics_{RUN_NAME}.json', 'w'), indent=2)
# zip models/, metrics json, plots and manifest (the large feature cache is left out)
pkg = f'/content/aawf_trained_{RUN_NAME}.zip'
with zipfile.ZipFile(pkg, 'w', zipfile.ZIP_DEFLATED) as z:
    for dp, _, fns in os.walk(OUT_DIR):
        for fn in fns:
            if fn != 'features.npz':
                full = os.path.join(dp, fn)
                z.write(full, arcname=os.path.join(RUN_NAME, os.path.relpath(full, OUT_DIR)))
print('package:', pkg, f'{os.path.getsize(pkg)/1e6:.2f} MB')
print(json.dumps(summary, indent=1))
from google.colab import files as _f
_f.download(pkg)
""")

md(r"""
## 12. Unseen-generator evaluation (GenImage): next phase, scaffold only
CIFAKE cannot test cross-generator generalisation. The next step is to extract features with the same
`featurize.global_features_batch`, train on some GenImage generators and test on a held-out one,
using `AILikenessClassifier.train(..., groups=generator)`. Report the held-out AUC as the
cross-generator result.
```python
# X_all = featurize.global_features_batch(imgs, cfg, deep); gen_all = generator name per image
# te = gen_all == 'held_out_generator'
# clf_x = AILikenessClassifier(); clf_x.train(X_all[~te], y_all[~te], groups=gen_all[~te])
# print(metrics.pretty(metrics.binary_report(y_all[te], clf_x.predict_batch(X_all[te])), 'Unseen generator:'))
```
""")


def main():
    nb = {"cells": [], "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"}},
        "nbformat": 4, "nbformat_minor": 0}
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    out = pathlib.Path(__file__).resolve().parents[1] / "ai_detection_module" / "Train_AI_Detector_Colab.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, f"({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
