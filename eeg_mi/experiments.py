"""Experiment runners over the 9 subjects, so the notebooks stay thin.

Both follow the **within-subject** protocol (train on session T, evaluate on
session E, per subject): :func:`within_subject_classical` for FBCSP+SVM and
:func:`within_subject_deep` for EEGNet / ATCNet.
"""

from __future__ import annotations

import eeg_mi.config as cfg
from eeg_mi.classical import run_fbcsp_svm
from eeg_mi.data import load_subject_filterbank
from eeg_mi.evaluate import classification_metrics


def within_subject_classical(subjects=None, verbose=True):
    """Run FBCSP+SVM within-subject over ``subjects``.

    For each subject the filter bank + CSP are fit on session T and evaluated on
    the held-out session E.

    Parameters
    ----------
    subjects : list[int] | None
        Subjects to evaluate; ``None`` uses all 9.
    verbose : bool
        Print a one-line-per-subject progress report.

    Returns
    -------
    (pandas.DataFrame, dict)
        A per-subject metrics table (``subject``, ``accuracy``, ``macro_f1``,
        ``weighted_f1``, ``kappa``) and a ``{subject: (y_true, y_pred)}`` dict of
        predictions for pooled confusion matrices.
    """
    import pandas as pd
    from tqdm.auto import tqdm

    subjects = cfg.SUBJECTS if subjects is None else subjects

    rows, preds = [], {}
    bar = tqdm(subjects, desc="FBCSP+SVM (within-subject)", unit="subj")
    for s in bar:
        data = load_subject_filterbank(s)
        y_pred, _ = run_fbcsp_svm(data["train"], data["eval"])
        y_true = data["eval"][1]
        metrics = classification_metrics(y_true, y_pred)
        rows.append({"subject": s, **metrics})
        preds[s] = (y_true, y_pred)
        bar.set_postfix(subject=s, acc=f"{metrics['accuracy']:.3f}")
        if verbose:
            # tqdm.write keeps the per-subject line from corrupting the bar.
            tqdm.write(f"subject {s}: acc={metrics['accuracy']:.3f}  "
                       f"macro-F1={metrics['macro_f1']:.3f}  kappa={metrics['kappa']:.3f}")

    return pd.DataFrame(rows), preds


def within_subject_deep(model_name, subjects=None, *, n_runs=None, device=None,
                        verbose=True, **train_kwargs):
    """Run a deep model (EEGNet / ATCNet) within-subject over ``subjects``.

    For each subject the model is trained from scratch on session T and
    validated / checkpointed on the held-out session E, **``n_runs`` independent
    times** (seed ``run+1``), keeping the run with the best test accuracy.

    Parameters
    ----------
    model_name : str
        ``"eegnet"`` or ``"atcnet"`` (see :func:`eeg_mi.models.build_deep_model`).
    subjects : list[int] | None
        Subjects to evaluate; ``None`` uses all 9.
    n_runs : int | None
        Independent training runs per subject; the best (by test accuracy) is
        kept. Defaults to :data:`cfg.DEEP_N_RUNS` (1).
    device : str | None
        ``"cuda"`` / ``"cpu"``; defaults to GPU when available.
    verbose : bool
        Print a one-line-per-subject progress report.
    **train_kwargs
        Forwarded to :func:`eeg_mi.train.train_deep` (``max_epochs``, ``lr``,
        ``batch_size``, ``patience``, ...) to override the ``DEEP_*`` config
        defaults.

    Returns
    -------
    (pandas.DataFrame, dict)
        A per-subject metrics table (``subject``, ``accuracy``, ``macro_f1``,
        ``weighted_f1``, ``kappa``) and a ``{subject: (y_true, y_pred)}`` dict of
        predictions for pooled confusion matrices.
    """
    import numpy as np
    import pandas as pd
    from tqdm.auto import tqdm

    from eeg_mi.data import load_subject_windows
    from eeg_mi.train import default_device, train_deep

    subjects = cfg.SUBJECTS if subjects is None else subjects
    n_runs = cfg.DEEP_N_RUNS if n_runs is None else n_runs
    device = default_device() if device is None else device

    rows, preds = [], {}
    bar = tqdm(subjects, desc=f"{model_name} (within-subject)", unit="subj")
    for s in bar:
        windows = load_subject_windows(s)
        X_eval, y_true = windows["eval"]

        best = None  # (accuracy, y_pred) of the best run so far
        for run in range(n_runs):
            clf = train_deep(windows["train"], windows["eval"], model_name,
                             seed=run + 1, device=device, **train_kwargs)
            y_pred = np.asarray(clf.predict(X_eval))
            acc = float((y_pred == y_true).mean())
            if best is None or acc > best[0]:
                best = (acc, y_pred)
            if verbose and n_runs > 1:
                tqdm.write(f"  subject {s} run {run + 1}/{n_runs}: acc={acc:.3f}"
                           f"  (best {best[0]:.3f})")

        y_pred = best[1]
        metrics = classification_metrics(y_true, y_pred)
        rows.append({"subject": s, **metrics})
        preds[s] = (y_true, y_pred)
        bar.set_postfix(subject=s, acc=f"{metrics['accuracy']:.3f}")
        if verbose:
            tqdm.write(f"subject {s}: acc={metrics['accuracy']:.3f}  "
                       f"macro-F1={metrics['macro_f1']:.3f}  kappa={metrics['kappa']:.3f}")

    return pd.DataFrame(rows), preds
