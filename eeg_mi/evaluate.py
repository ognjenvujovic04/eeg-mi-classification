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


def save_predictions(name, preds):
    """Write ``{fold: (y_true, y_pred)}`` to ``results/preds/{name}.npz``.

    Git-ignored: raw per-trial labels are regenerable from a rerun with the
    fixed seed, so only the derived metrics/figures are committed.
    """
    folds = sorted(preds)
    y_true = np.concatenate([np.asarray(preds[f][0]) for f in folds])
    y_pred = np.concatenate([np.asarray(preds[f][1]) for f in folds])
    fold = np.concatenate([np.full(len(preds[f][0]), f, dtype=int) for f in folds])
    path = cfg.PREDS_DIR / f"{name}.npz"
    np.savez(path, y_true=y_true, y_pred=y_pred, fold=fold)
    return path


def load_predictions(name):
    """Load predictions written by :func:`save_predictions`."""
    data = np.load(cfg.PREDS_DIR / f"{name}.npz")
    y_true, y_pred, fold = data["y_true"], data["y_pred"], data["fold"]
    return {int(f): (y_true[fold == f], y_pred[fold == f]) for f in np.unique(fold)}


def save_history(name, histories):
    """Write ``{fold: [per-epoch dict, ...]}`` to ``results/history/{name}.json``.

    Git-ignored, same rationale as :func:`save_predictions`; the committed
    training-curve figures are the artifact that matters for the report.
    """
    path = cfg.HISTORY_DIR / f"{name}.json"
    path.write_text(json.dumps(histories, indent=2, default=_json_default))
    return path


def load_history(name):
    """Load histories written by :func:`save_history` (fold keys cast to ``int``)."""
    raw = json.loads((cfg.HISTORY_DIR / f"{name}.json").read_text())
    return {int(k): v for k, v in raw.items()}


def plot_training_curves(histories, ncols=3, figsize=None, suptitle=None):
    """Grid of per-fold training curves: loss (left axis) + accuracy (right axis).

    ``histories`` is ``{fold: [{"epoch", "train_loss", "valid_loss", "train_acc",
    "valid_acc"}, ...]}`` (see :func:`eeg_mi.train.extract_history`). Train curves
    are solid, validation curves dashed, one subplot per fold.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    folds = sorted(histories, key=int)
    n = len(folds)
    ncols = min(ncols, n)
    nrows = -(-n // ncols)
    figsize = figsize or (4.2 * ncols, 3.2 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for idx, fold in enumerate(folds):
        ax = axes[idx // ncols][idx % ncols]
        rows = histories[fold]
        epochs = [r["epoch"] for r in rows]
        ax.plot(epochs, [r["train_loss"] for r in rows], color="tab:blue", ls="-")
        ax.plot(epochs, [r["valid_loss"] for r in rows], color="tab:blue", ls="--")
        ax.set_ylabel("loss", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")
        ax.set_xlabel("epoch")
        ax.set_title(f"subject {fold}")

        ax2 = ax.twinx()
        ax2.plot(epochs, [r["train_acc"] for r in rows], color="tab:orange", ls="-")
        ax2.plot(epochs, [r["valid_acc"] for r in rows], color="tab:orange", ls="--")
        ax2.set_ylabel("accuracy", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")
        ax2.set_ylim(0, 1)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    handles = [
        Line2D([], [], color="tab:blue", ls="-", label="train loss"),
        Line2D([], [], color="tab:blue", ls="--", label="valid loss"),
        Line2D([], [], color="tab:orange", ls="-", label="train acc"),
        Line2D([], [], color="tab:orange", ls="--", label="valid acc"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4,
              bbox_to_anchor=(0.5, 1.04), fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, y=1.08)
    fig.tight_layout()
    return fig


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON-serialisable: {type(obj)}")
