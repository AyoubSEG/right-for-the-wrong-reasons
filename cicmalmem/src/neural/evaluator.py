# src/neural/evaluator.py
# ============================================================
#  CIC-MalMem-2022 audit — Detection metrics and plots
# ============================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, matthews_corrcoef,
                             balanced_accuracy_score, confusion_matrix,
                             classification_report)

from src.config import FIGURES_DIR


def detection_metrics(y_true, y_pred, y_proba=None, n_classes=2) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    binary = n_classes == 2
    avg = "binary" if binary else "macro"
    out = dict(
        accuracy=accuracy_score(y_true, y_pred),
        balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred, average=avg, zero_division=0),
        precision=precision_score(y_true, y_pred, average=avg, zero_division=0),
        recall=recall_score(y_true, y_pred, average=avg, zero_division=0),
        mcc=matthews_corrcoef(y_true, y_pred),
        auc_roc=np.nan,
    )
    if y_proba is not None:
        try:
            out["auc_roc"] = (roc_auc_score(y_true, y_proba[:, 1]) if binary else
                              roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
        except ValueError:
            pass
    return out


def per_class_report(y_true, y_pred, class_names) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=list(range(len(class_names))),
                                target_names=class_names, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


def plot_confusion(y_true, y_pred, class_names, title, fname):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{pct[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center",
                    fontsize=8, color="white" if pct[i, j] > 55 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="% of true class")
    fig.tight_layout()
    path = FIGURES_DIR / fname
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    return path
