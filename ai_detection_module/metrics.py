"""Measured evaluation metrics. No number is produced except from real y_true/y_pred.

Reports accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and the
false-positive rate (authentic images wrongly flagged as AI) -- the error type
that matters most for an ownership system, since it would wrongly accuse a
genuine image.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)


def binary_report(y_true, y_score, threshold: float = 0.5) -> dict:
    """y_true in {0,1} (1=AI), y_score = P(AI) in [0,1]."""
    y_true = np.asarray(y_true, int)
    y_score = np.asarray(y_score, float)
    y_pred = (y_score >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0          # authentic flagged as AI
    fnr = fn / (fn + tp) if (fn + tp) else 0.0          # AI missed

    out = {
        "n": int(len(y_true)),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp),
                             "fn": int(fn), "tp": int(tp)},
    }
    # AUC needs both classes present
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    else:
        out["roc_auc"] = None
    return out


def pretty(report: dict, title: str = "") -> str:
    cm = report["confusion_matrix"]
    lines = []
    if title:
        lines.append(title)
    lines.append(f"  n={report['n']}  thr={report['threshold']:.2f}")
    for k in ["accuracy", "precision", "recall", "f1",
              "roc_auc", "false_positive_rate", "false_negative_rate"]:
        v = report.get(k)
        lines.append(f"  {k:20s}: {'n/a' if v is None else f'{v:.4f}'}")
    lines.append(f"  confusion (rows=true 0/1, cols=pred 0/1): "
                 f"[[{cm['tn']},{cm['fp']}],[{cm['fn']},{cm['tp']}]]")
    return "\n".join(lines)
