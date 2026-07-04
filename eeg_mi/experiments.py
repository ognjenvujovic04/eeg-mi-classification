"""Experiment runners over the 9 subjects.

The **within-subject** protocol (train on session T, evaluate on session E, per
subject) for the FBCSP+SVM classical baseline. LOSO / cross-subject and the deep
models are added in later commits; keeping the loop here lets the notebooks stay
thin.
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
