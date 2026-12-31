"""Deep-model training via braindecode's ``EEGClassifier`` (skorch).

One place that wires up the training recipe (config-driven via the ``DEEP_*``
constants in :mod:`eeg_mi.config`):

* **Adam**, lr 1e-3, batch 64, cross-entropy.
* **Validation set = the caller-supplied ``valid_set``** (a stratified split of
  the *training* session for both the within-subject and LOSO runners), with the
  best-validation-accuracy weights restored (``EarlyStopping``, patience 100).
  It falls back to ``eval_set`` only when no ``valid_set`` is given.
* **ReduceLROnPlateau** on validation loss (factor 0.9, patience 20, min 1e-4).

The experiment runner and notebooks call a single :func:`train_deep` for
identical, reproducible behaviour.
"""

from __future__ import annotations

import eeg_mi.config as cfg
from eeg_mi.models import build_deep_model


def default_device():
    """``"cuda"`` when a GPU is visible to torch, else ``"cpu"``."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _set_seed(seed, device):
    """Seed python/numpy/torch (and CUDA) for reproducible training."""
    from braindecode.util import set_random_seeds

    set_random_seeds(seed=seed, cuda=(device == "cuda"))


def make_classifier(model, valid_set, *, max_epochs, lr, weight_decay,
                    batch_size, patience, device):
    """Build the ``EEGClassifier`` around an (already constructed) ``model``.

    ``valid_set`` is a ``skorch`` ``Dataset`` wrapping the validation split —
    a stratified slice of the *training* session, not the test session, for both
    protocols — on which validation and checkpointing both run. The best epoch by
    **validation accuracy** is restored via ``EarlyStopping(load_best=True)``.
    """
    import torch
    from braindecode import EEGClassifier
    from skorch.callbacks import EarlyStopping, EpochScoring, LRScheduler
    from skorch.helper import predefined_split
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    return EEGClassifier(
        model,
        classes=list(range(cfg.N_CLASSES)),
        criterion=torch.nn.CrossEntropyLoss,
        optimizer=torch.optim.Adam,
        optimizer__lr=lr,
        optimizer__weight_decay=weight_decay,
        # Validate on the caller-supplied split (never the test session in the runners).
        train_split=predefined_split(valid_set),
        batch_size=batch_size,
        max_epochs=max_epochs,
        iterator_train__shuffle=True,
        callbacks=[
            # Train-set accuracy, for training-curve plots (skorch tracks
            # valid_acc by default but not train_acc).
            ("train_acc",
             EpochScoring("accuracy", name="train_acc", on_train=True,
                         lower_is_better=False)),
            # Decay the LR when valid_loss plateaus.
            ("lr_scheduler",
             LRScheduler(policy=ReduceLROnPlateau, monitor="valid_loss",
                         factor=cfg.DEEP_LR_FACTOR, patience=cfg.DEEP_LR_PATIENCE,
                         min_lr=cfg.DEEP_LR_MIN)),
            # Keep the best-validation-accuracy weights.
            ("early_stopping",
             EarlyStopping(monitor="valid_acc", lower_is_better=False,
                           patience=patience, load_best=True)),
        ],
        device=device,
        verbose=1,
    )


def train_deep(train_set, eval_set, model_name, *, max_epochs=None, lr=None,
               weight_decay=None, batch_size=None, patience=None, seed=None,
               device=None, valid_set=None):
    """Build, seed and fit a deep model on the training set, validating on ``valid_set``.

    ``train_set`` / ``eval_set`` are ``(X, y)`` array tuples from
    :func:`eeg_mi.data.load_subject_windows` (``X`` shaped ``(n_trials, 22, 1125)``).
    Validation / checkpointing happen on ``valid_set`` when supplied — the
    runners pass a stratified split of the training session, keeping the test
    session leakage-free — otherwise they fall back to ``eval_set``. All
    hyper-parameters default to the ``DEEP_*`` values in :mod:`eeg_mi.config`.

    Returns
    -------
    braindecode.EEGClassifier
        The fitted classifier (best-``valid_acc`` weights restored).
    """
    from skorch.dataset import Dataset

    max_epochs = cfg.DEEP_MAX_EPOCHS if max_epochs is None else max_epochs
    lr = cfg.DEEP_LR if lr is None else lr
    weight_decay = cfg.DEEP_WEIGHT_DECAY if weight_decay is None else weight_decay
    batch_size = cfg.DEEP_BATCH_SIZE if batch_size is None else batch_size
    patience = cfg.DEEP_PATIENCE if patience is None else patience
    seed = cfg.SEED if seed is None else seed
    device = default_device() if device is None else device

    _set_seed(seed, device)

    X_train, y_train = train_set
    X_eval, y_eval = eval_set
    n_chans, n_times = X_train.shape[1], X_train.shape[2]
    model = build_deep_model(model_name, n_chans=n_chans, n_times=n_times)

    if valid_set is None:
        valid_set = (X_eval, y_eval)
    X_valid, y_valid = valid_set
    valid_dataset = Dataset(X_valid, y_valid)
    clf = make_classifier(
        model, valid_dataset, max_epochs=max_epochs, lr=lr,
        weight_decay=weight_decay, batch_size=batch_size, patience=patience,
        device=device,
    )
    clf.fit(X_train, y=y_train)
    return clf


def extract_history(clf):
    """Per-epoch ``train``/``valid`` loss and accuracy from a fitted classifier.

    Returns a list of plain-``dict`` rows (JSON-serialisable), one per epoch,
    with keys ``epoch``, ``train_loss``, ``valid_loss``, ``train_acc``,
    ``valid_acc`` — the shape :func:`eeg_mi.evaluate.save_history` and
    :func:`eeg_mi.evaluate.plot_training_curves` expect.
    """
    keys = ("train_loss", "valid_loss", "train_acc", "valid_acc")
    return [
        {"epoch": int(row["epoch"]), **{k: float(row[k]) for k in keys}}
        for row in clf.history
    ]
