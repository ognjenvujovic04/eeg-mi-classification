"""Metrics, confusion-matrix plotting and results I/O.

Shared by every model (classical and deep) so the notebooks compute and plot
results the same way. Metrics follow ``CLAUDE.md``: macro-F1, weighted-F1,
accuracy, plus Cohen's kappa (chance-corrected agreement, a nice extra for a
4-class problem) and confusion matrices.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

import eeg_mi.config as cfg


def classification_metrics(y_true, y_pred):
    """Return the standard metric dict for one set of predictions."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def plot_confusion_matrix(y_true, y_pred, ax=None, class_names=None,
                          title=None, normalize=True):
    """Plot a (row-normalised) confusion matrix onto ``ax``.

    Rows are true classes, columns predicted; normalising by row shows per-class
    recall, which is the most readable form for a balanced 4-class problem.
    """
    import matplotlib.pyplot as plt

    class_names = cfg.CLASS_NAMES if class_names is None else class_names
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(labels, class_names, rotation=45, ha="right")
    ax.set_yticks(labels, class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    if title:
        ax.set_title(title)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, val, ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=9)
    return ax


def summarize(df, metrics=("accuracy", "macro_f1", "weighted_f1", "kappa")):
    """Append a mean +/- std ``'mean'`` row to a per-subject results frame."""
    import pandas as pd

    mean_row = {"subject": "mean"}
    for m in metrics:
        mean_row[m] = df[m].mean()
    return pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)


def save_results(name, payload):
    """Write ``payload`` to ``results/metrics_{name}.json`` and return the path."""
    path = cfg.RESULTS_DIR / f"metrics_{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=_json_default))
    return path


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON-serialisable: {type(obj)}")
