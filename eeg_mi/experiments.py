"""Experiment runners over the 9 subjects, so the notebooks stay thin.

Both follow the **within-subject** protocol (train on session T, evaluate on
session E, per subject): :func:`within_subject_classical` for FBCSP+SVM and
:func:`within_subject_deep` for EEGNet / ATCNet.
"""

from __future__ import annotations

import eeg_mi.config as cfg
from eeg_mi.classical import run_fbcsp_svm
from eeg_mi.data import (
    _make_stratified_train_valid_split,
    load_loso_filterbank,
    load_loso_windows,
    load_subject_filterbank,
)
from eeg_mi.evaluate import classification_metrics


def loso_classical(subjects=None, verbose=True):
    """Run FBCSP+SVM in a leave-one-subject-out protocol.

    Unlike the deep runner, FBCSP+SVM needs no held-out validation split: the
    SVM's ``C``/``gamma`` are already chosen by cross-validation *within* the
    training fold (see :func:`eeg_mi.classical.run_fbcsp_svm`), so the full
    8-subject training pool is used directly — carving out a fixed validation
    slice here would only shrink the training set for no benefit.

    Parameters
    ----------
    subjects : list[int] | None
        Subjects to hold out (one LOSO fold each); ``None`` uses all 9.
    verbose : bool
        Print a one-line-per-fold progress report.

    Returns
    -------
    (pandas.DataFrame, dict)
        A per-subject (held-out fold) metrics table and a
        ``{subject: (y_true, y_pred)}`` dict of predictions.
    """
    import pandas as pd
    from tqdm.auto import tqdm

    subjects = cfg.SUBJECTS if subjects is None else subjects

    rows, preds = [], {}
    bar = tqdm(subjects, desc="FBCSP+SVM (LOSO)", unit="subj")
    for s in bar:
        data = load_loso_filterbank(s)
        y_pred, _ = run_fbcsp_svm(data["train"], data["eval"])
        y_true = data["eval"][1]
        metrics = classification_metrics(y_true, y_pred)
        rows.append({"subject": s, **metrics})
        preds[s] = (y_true, y_pred)
        bar.set_postfix(subject=s, acc=f"{metrics['accuracy']:.3f}")
        if verbose:
            tqdm.write(f"subject {s}: acc={metrics['accuracy']:.3f}  "
                       f"macro-F1={metrics['macro_f1']:.3f}  kappa={metrics['kappa']:.3f}")

    return pd.DataFrame(rows), preds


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


def loso_deep(model_name, subjects=None, *, n_runs=None, device=None,
              verbose=True, valid_size=0.2, random_state=None, **train_kwargs):
    """Run a deep model (EEGNet / ATCNet) in a leave-one-subject-out protocol.

    For each held-out subject, the model trains on the pooled training-session
    (T) data of the other 8 subjects (:func:`eeg_mi.data.load_loso_windows`).
    A stratified ``valid_size`` fraction of that *pooled training pool* is
    carved out via :func:`eeg_mi.data._make_stratified_train_valid_split` for
    early stopping / LR scheduling / run selection — the held-out subject's
    eval session is never touched until the final prediction, so (unlike
    ``within_subject_deep``) this protocol reports an honest generalization
    estimate.

    Parameters
    ----------
    model_name : str
        ``"eegnet"`` or ``"atcnet"`` (see :func:`eeg_mi.models.build_deep_model`).
    subjects : list[int] | None
        Subjects to hold out (one LOSO fold each); ``None`` uses all 9.
    n_runs : int | None
        Independent training runs per fold; the best (by validation accuracy on
        the training-pool split) is kept. Defaults to :data:`cfg.DEEP_N_RUNS` (1).
    device : str | None
        ``"cuda"`` / ``"cpu"``; defaults to GPU when available.
    verbose : bool
        Print a one-line-per-fold progress report.
    valid_size : float
        Fraction of the pooled training subjects' data held out as the
        early-stopping validation split. Default 0.2.
    random_state : int | None
        Seed for the train/valid split; defaults to :data:`cfg.SEED`.
    **train_kwargs
        Forwarded to :func:`eeg_mi.train.train_deep` (``max_epochs``, ``lr``,
        ``batch_size``, ``patience``, ...) to override the ``DEEP_*`` config
        defaults.

    Returns
    -------
    (pandas.DataFrame, dict, dict)
        A per-subject (held-out fold) metrics table, a
        ``{subject: (y_true, y_pred)}`` dict of predictions, and a
        ``{subject: [per-epoch dict, ...]}`` dict of training histories
        (:func:`eeg_mi.train.extract_history`) for the kept (best) run.
    """
    import numpy as np
    import pandas as pd
    from tqdm.auto import tqdm

    from eeg_mi.train import default_device, extract_history, train_deep

    subjects = cfg.SUBJECTS if subjects is None else subjects
    n_runs = cfg.DEEP_N_RUNS if n_runs is None else n_runs
    device = default_device() if device is None else device

    rows, preds, histories = [], {}, {}
    bar = tqdm(subjects, desc=f"{model_name} (LOSO)", unit="subj")
    for s in bar:
        windows = load_loso_windows(s)
        X_eval, y_true = windows["eval"]
        X_train, y_train = windows["train"]
        X_train, y_train, X_valid, y_valid = _make_stratified_train_valid_split(
            X_train,
            y_train,
            test_size=valid_size,
            random_state=cfg.SEED if random_state is None else random_state + s,
        )

        best = None  # (valid_accuracy, y_pred, history) of the best run so far
        for run in range(n_runs):
            clf = train_deep(
                (X_train, y_train),
                (X_eval, y_true),
                model_name,
                seed=run + 1,
                device=device,
                valid_set=(X_valid, y_valid),
                **train_kwargs,
            )
            # Select the best run by the held-out VALIDATION accuracy (a split of
            # the training pool), never the test subject -- so run selection stays
            # leakage-free too.
            val_acc = float((np.asarray(clf.predict(X_valid)) == y_valid).mean())
            y_pred = np.asarray(clf.predict(X_eval))
            if best is None or val_acc > best[0]:
                best = (val_acc, y_pred, extract_history(clf))
            if verbose and n_runs > 1:
                tqdm.write(f"  subject {s} run {run + 1}/{n_runs}: "
                           f"val_acc={val_acc:.3f}  (best {best[0]:.3f})")

        y_pred = best[1]
        metrics = classification_metrics(y_true, y_pred)
        rows.append({"subject": s, **metrics})
        preds[s] = (y_true, y_pred)
        histories[s] = best[2]
        bar.set_postfix(subject=s, acc=f"{metrics['accuracy']:.3f}")
        if verbose:
            tqdm.write(f"subject {s}: acc={metrics['accuracy']:.3f}  "
                       f"macro-F1={metrics['macro_f1']:.3f}  kappa={metrics['kappa']:.3f}")

    return pd.DataFrame(rows), preds, histories


def within_subject_deep(model_name, subjects=None, *, n_runs=None, device=None,
                        verbose=True, valid_size=0.2, random_state=None,
                        **train_kwargs):
    """Run a deep model (EEGNet / ATCNet) within-subject over ``subjects``.

    For each subject the model is trained from scratch on session T, **``n_runs``
    independent times** (seed ``run+1``). A stratified ``valid_size`` fraction of
    session T is carved out via
    :func:`eeg_mi.data._make_stratified_train_valid_split` and used for early
    stopping / LR scheduling / run selection — the held-out session E is never
    touched until the final prediction, so (like ``loso_deep``) this reports a
    leakage-free within-subject estimate. The kept run is the one with the best
    **validation** accuracy, not test accuracy.

    Parameters
    ----------
    model_name : str
        ``"eegnet"`` or ``"atcnet"`` (see :func:`eeg_mi.models.build_deep_model`).
    subjects : list[int] | None
        Subjects to evaluate; ``None`` uses all 9.
    n_runs : int | None
        Independent training runs per subject; the best (by validation accuracy)
        is kept. Defaults to :data:`cfg.DEEP_N_RUNS` (1).
    device : str | None
        ``"cuda"`` / ``"cpu"``; defaults to GPU when available.
    verbose : bool
        Print a one-line-per-subject progress report.
    valid_size : float
        Fraction of session T held out as the early-stopping validation split.
        Default 0.2.
    random_state : int | None
        Seed for the train/valid split; defaults to :data:`cfg.SEED`.
    **train_kwargs
        Forwarded to :func:`eeg_mi.train.train_deep` (``max_epochs``, ``lr``,
        ``batch_size``, ``patience``, ...) to override the ``DEEP_*`` config
        defaults.

    Returns
    -------
    (pandas.DataFrame, dict, dict)
        A per-subject metrics table (``subject``, ``accuracy``, ``macro_f1``,
        ``weighted_f1``, ``kappa``), a ``{subject: (y_true, y_pred)}`` dict of
        predictions for pooled confusion matrices, and a
        ``{subject: [per-epoch dict, ...]}`` dict of training histories
        (:func:`eeg_mi.train.extract_history`) for the kept (best) run.
    """
    import numpy as np
    import pandas as pd
    from tqdm.auto import tqdm

    from eeg_mi.data import load_subject_windows
    from eeg_mi.train import default_device, extract_history, train_deep

    subjects = cfg.SUBJECTS if subjects is None else subjects
    n_runs = cfg.DEEP_N_RUNS if n_runs is None else n_runs
    device = default_device() if device is None else device

    rows, preds, histories = [], {}, {}
    bar = tqdm(subjects, desc=f"{model_name} (within-subject)", unit="subj")
    for s in bar:
        windows = load_subject_windows(s)
        X_eval, y_true = windows["eval"]
        X_train, y_train = windows["train"]
        X_train, y_train, X_valid, y_valid = _make_stratified_train_valid_split(
            X_train,
            y_train,
            test_size=valid_size,
            random_state=cfg.SEED if random_state is None else random_state + s,
        )

        best = None  # (valid_accuracy, y_pred, history) of the best run so far
        for run in range(n_runs):
            clf = train_deep(
                (X_train, y_train),
                (X_eval, y_true),
                model_name,
                seed=run + 1,
                device=device,
                valid_set=(X_valid, y_valid),
                **train_kwargs,
            )
            # Select the best run by the T-internal VALIDATION accuracy, never
            # the test session -- so run selection stays leakage-free too.
            val_acc = float((np.asarray(clf.predict(X_valid)) == y_valid).mean())
            y_pred = np.asarray(clf.predict(X_eval))
            if best is None or val_acc > best[0]:
                best = (val_acc, y_pred, extract_history(clf))
            if verbose and n_runs > 1:
                tqdm.write(f"  subject {s} run {run + 1}/{n_runs}: "
                           f"val_acc={val_acc:.3f}  (best {best[0]:.3f})")

        y_pred = best[1]
        metrics = classification_metrics(y_true, y_pred)
        rows.append({"subject": s, **metrics})
        preds[s] = (y_true, y_pred)
        histories[s] = best[2]
        bar.set_postfix(subject=s, acc=f"{metrics['accuracy']:.3f}")
        if verbose:
            tqdm.write(f"subject {s}: acc={metrics['accuracy']:.3f}  "
                       f"macro-F1={metrics['macro_f1']:.3f}  kappa={metrics['kappa']:.3f}")

    return pd.DataFrame(rows), preds, histories
