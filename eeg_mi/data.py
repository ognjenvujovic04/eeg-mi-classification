"""Data loading and preprocessing for BCI IV 2a.

Three entry points, from light to heavy:

* :func:`load_raw_dataset` — raw MNE ``Raw`` objects via MOABB, for the
  exploration notebook. Stays off braindecode/torch so 01_data runs before the
  deep stack is installed.
* :func:`load_subject_filterbank` — filter-bank epochs for the classical FBCSP.
* :func:`load_subject_windows` — epoched windows for the deep models.

Importing :mod:`eeg_mi.config` redirects the dataset cache into the repo-local
``data/`` folder.
"""

from __future__ import annotations

import numpy as np

import eeg_mi.config as cfg  # noqa: F401  (import triggers the data-dir redirect)
from eeg_mi.config import SUBJECTS


class _Recording:
    """One ``(subject, session, run)`` recording: an MNE ``Raw`` via ``.raw``
    and a metadata ``pandas.Series`` via ``.description``."""

    def __init__(self, raw, description):
        self.raw = raw
        self.description = description


class RawRecordings:
    """A ``.datasets`` list of :class:`_Recording` objects, mirroring the slice
    of braindecode's ``BaseConcatDataset`` API the exploration notebook uses."""

    def __init__(self, datasets):
        self.datasets = datasets

    def __len__(self):
        return len(self.datasets)


def ensure_dataset_downloaded(subject_ids=None, verbose=True):
    """Download the BCI IV 2a cache into ``data/`` if not already present.

    Idempotent: subjects with cached ``.mat`` files are skipped, so "Restart &
    Run All" downloads nothing after the first ~500 MB fetch.

    Parameters
    ----------
    subject_ids : int | list[int] | None
        Subject(s) to ensure. ``None`` covers all 9 subjects.
    verbose : bool
        Print a one-line-per-subject progress report.

    Returns
    -------
    pathlib.Path
        :data:`eeg_mi.config.DATA_DIR`.
    """
    from moabb.datasets import BNCI2014_001

    if subject_ids is None:
        subject_ids = SUBJECTS
    elif isinstance(subject_ids, int):
        subject_ids = [subject_ids]

    dataset = BNCI2014_001()
    n_downloaded = 0
    for s in subject_ids:
        # BNCI 2a ships one train (T) and one eval (E) .mat per subject.
        cached = bool(list(cfg.DATA_DIR.rglob(f"A{s:02d}T.mat"))) and bool(
            list(cfg.DATA_DIR.rglob(f"A{s:02d}E.mat"))
        )
        if cached:
            if verbose:
                print(f"subject {s}: cached")
            continue
        if verbose:
            print(f"subject {s}: downloading ...", flush=True)
        dataset.download(subject_list=[s])
        n_downloaded += 1

    if verbose:
        print(
            f"\nDataset ready in {cfg.DATA_DIR} "
            f"({len(subject_ids)} subjects, {n_downloaded} downloaded this run)."
        )
    return cfg.DATA_DIR


def load_raw_dataset(subject_ids=None):
    """Load raw (unprocessed) BCI IV 2a recordings via MOABB.

    Parameters
    ----------
    subject_ids : int | list[int] | None
        Subject(s) to load. ``None`` loads all 9 subjects. A single int loads
        one subject.

    Returns
    -------
    RawRecordings
        Per-(subject, session, run) recordings read from the ``data/`` cache
        (run :func:`ensure_dataset_downloaded` first).
    """
    import pandas as pd
    from moabb.datasets import BNCI2014_001

    if subject_ids is None:
        subject_ids = SUBJECTS
    elif isinstance(subject_ids, int):
        subject_ids = [subject_ids]

    # data[subject][session][run] -> mne.io.Raw
    data = BNCI2014_001().get_data(subjects=subject_ids)

    recordings = []
    for subject in subject_ids:
        sessions = data[subject]
        for session in sessions:
            runs = sessions[session]
            for run in sorted(runs, key=lambda r: int(r)):
                description = pd.Series(
                    {"subject": subject, "session": session, "run": run}
                )
                recordings.append(_Recording(runs[run], description))

    return RawRecordings(recordings)


def describe_dataset(dataset):
    """Per-recording summary table: one row per (subject, session, run) with
    channel count, sampling rate, duration and cue-annotation count."""
    import pandas as pd

    rows = []
    for ds in dataset.datasets:
        raw = ds.raw
        desc = ds.description
        rows.append(
            {
                "subject": desc["subject"],
                "session": desc["session"],
                "run": desc["run"],
                "n_channels": len(raw.ch_names),
                "sfreq": raw.info["sfreq"],
                "duration_s": round(raw.n_times / raw.info["sfreq"], 1),
                "n_events": len(raw.annotations),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Preprocessing / epoching for the classical baseline
# --------------------------------------------------------------------------- #
# MOABB labels the two BCI IV 2a sessions "0train" (session T) and "1test"
# (session E). We normalise them to the neutral "train" / "eval" keys used by
# the within-subject protocol (train on T, evaluate on E).
SESSION_LABELS = {"0train": "train", "1test": "eval"}


def _labels_from_events(events, event_id):
    """Map MNE event codes to class indices in :data:`cfg.CLASS_NAMES` order.

    ``mne.events_from_annotations`` assigns arbitrary integer codes to the cue
    names; this translates each trial's code back to the fixed 0..3 order so
    labels are consistent across subjects and bands.
    """
    import numpy as np

    code_to_name = {code: name for name, code in event_id.items()}
    return np.array(
        [cfg.CLASS_NAMES.index(str(code_to_name[c])) for c in events[:, -1]]
    )


def _session_raws(subject, sessions=None):
    """Load one subject and concatenate its runs into one ``Raw`` per session.

    ``sessions`` optionally restricts to a subset of MOABB session keys
    (``"0train"`` / ``"1test"``), so callers that only need one session (e.g.
    :func:`load_loso_filterbank` pooling the *training* session of 8 subjects)
    skip the other session entirely instead of paying its per-band filtering
    cost for data that gets thrown away.

    Returns ``{"0train": Raw, "1test": Raw}`` (or a subset); the two sessions
    are kept apart so the train/eval split never mixes them.
    """
    import mne

    by_session = {}
    for rec in load_raw_dataset(subject_ids=subject).datasets:
        sess = str(rec.description["session"])
        if sessions is not None and sess not in sessions:
            continue
        by_session.setdefault(sess, []).append(rec.raw)
    return {
        sess: mne.concatenate_raws([r.copy() for r in raws])
        for sess, raws in by_session.items()
    }


def _make_stratified_train_valid_split(X, y, test_size=0.2, random_state=None):
    """Create a clean train/validation split with class balance preserved."""
    from sklearn.model_selection import train_test_split

    X = np.asarray(X)
    y = np.asarray(y)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, y_train, X_valid, y_valid


def load_loso_filterbank(subject, bands=None, tmin=None, tmax=None):
    """Pool the 8 training subjects for a leave-one-subject-out fold.

    The returned train split is constructed by concatenating the per-subject
    training-session epochs from all subjects except ``subject``. The eval split
    is the held-out subject's evaluation-session epochs.

    Memory note: each pooling subject's *training* session only is loaded (the
    other 8 subjects' eval sessions are never needed here and would otherwise
    double the filter-bank memory for no benefit), one subject at a time, so
    peak memory stays close to the final pooled array size instead of also
    holding all 8 subjects' raw filter-bank output simultaneously -- with 9
    bands x ~280 trials x 22 channels x float64 per subject this otherwise
    scales into several GB and can OOM on memory-constrained runtimes (e.g.
    Colab's free tier).
    """
    import gc

    train_subjects = [s for s in SUBJECTS if s != subject]
    n_bands = len(cfg.FILTER_BANK if bands is None else bands)

    band_parts = [[] for _ in range(n_bands)]
    y_train_parts = []
    for s in train_subjects:
        X_bands, y = load_subject_filterbank(
            s, bands=bands, tmin=tmin, tmax=tmax, sessions=["0train"]
        )["train"]
        for band_idx in range(n_bands):
            band_parts[band_idx].append(X_bands[band_idx])
        y_train_parts.append(y)
        del X_bands, y
        gc.collect()

    train_bands = [np.concatenate(parts, axis=0) for parts in band_parts]
    del band_parts
    gc.collect()

    return {
        "train": (
            np.stack(train_bands, axis=0),
            np.concatenate(y_train_parts, axis=0),
        ),
        "eval": load_subject_filterbank(
            subject, bands=bands, tmin=tmin, tmax=tmax, sessions=["1test"]
        )["eval"],
    }


def load_subject_filterbank(subject, bands=None, tmin=None, tmax=None, sessions=None):
    """Filter-bank epochs for one subject — the input for FBCSP.

    For every band in :data:`cfg.FILTER_BANK` the subject's data is band-passed
    and epoched, giving one stack of trials per band (``y`` is identical across
    bands, so it is computed once).

    ``sessions`` optionally restricts processing to a subset of MOABB session
    keys (``"0train"`` / ``"1test"``, see :func:`_session_raws`) so callers
    that only need one session skip the (expensive, 9-band) filtering of the
    other one entirely.

    Returns
    -------
    dict
        ``{"train": (X_bands, y), "eval": (X_bands, y)}`` (or a subset if
        ``sessions`` was given) where ``X_bands`` is a
        ``(n_bands, n_trials, 22, n_times)`` array.
    """
    import mne
    import numpy as np

    bands = cfg.FILTER_BANK if bands is None else bands
    tmin = cfg.CLASSICAL_TRIAL_START_SEC if tmin is None else tmin
    tmax = cfg.CLASSICAL_TRIAL_STOP_SEC if tmax is None else tmax

    out = {}
    for sess, raw in _session_raws(subject, sessions=sessions).items():
        base = raw.copy().pick("eeg")
        events, event_id = mne.events_from_annotations(base, verbose="ERROR")
        band_stacks, y = [], None
        for l_freq, h_freq in bands:
            r = base.copy().filter(l_freq, h_freq, verbose="ERROR")
            epochs = mne.Epochs(
                r, events, event_id=event_id, tmin=tmin, tmax=tmax,
                baseline=None, preload=True, verbose="ERROR",
            )
            band_stacks.append(epochs.get_data(copy=True).astype("float64"))
            if y is None:
                y = _labels_from_events(epochs.events, event_id)
        out[SESSION_LABELS.get(sess, sess)] = (np.stack(band_stacks), y)
    return out


# --------------------------------------------------------------------------- #
# Preprocessing / windowing for the deep models (EEGNet, ATCNet)
# --------------------------------------------------------------------------- #
def _standardize_train_test(x_train, x_test):
    """Per-(channel, timepoint) z-score using **training** statistics, applied to
    both sessions (zero-variance columns keep scale 1)."""
    import numpy as np

    mean = x_train.mean(axis=0)                 # (n_chans, n_times)
    std = x_train.std(axis=0)                   # population std (ddof=0)
    std = np.where(std == 0.0, 1.0, std)
    return (x_train - mean) / std, (x_test - mean) / std


def load_loso_windows(subject, tmin=None, tmax=None, standardize=True):
    """Leave-one-subject-out windows pooled from the 8 training subjects."""
    train_subjects = [s for s in SUBJECTS if s != subject]

    train_sets = [
        load_subject_windows(s, tmin=tmin, tmax=tmax, standardize=False)
        for s in train_subjects
    ]
    X_train = np.concatenate([s["train"][0] for s in train_sets], axis=0)
    y_train = np.concatenate([s["train"][1] for s in train_sets], axis=0)
    X_eval, y_eval = load_subject_windows(
        subject, tmin=tmin, tmax=tmax, standardize=False
    )["eval"]

    if standardize:
        X_train, X_eval = _standardize_train_test(X_train, X_eval)

    return {
        "train": (X_train.astype("float32"), y_train.astype("int64")),
        "eval": (X_eval.astype("float32"), y_eval.astype("int64")),
    }


def load_subject_windows(subject, tmin=None, tmax=None, standardize=True):
    """Epoched deep-model input for one subject.

    1. **Pick** the 22 EEG channels (drop the 3 EOG + stim channels).
    2. **No band-pass** — the network learns its own spectral filters.
    3. **Epoch** the MI window ``[cue - 0.5 s, cue + 4.0 s]`` = 1125 samples via
       ``create_windows_from_events``.
    4. **Per-channel z-score** fit on the train session, applied to both
       (:func:`_standardize_train_test`).

    Returns plain numpy arrays so they plug straight into ``EEGClassifier.fit``
    and the test-session validation split — see :func:`eeg_mi.train.train_deep`.

    Parameters
    ----------
    subject : int
        Subject id (1-9).
    tmin, tmax : float | None
        MI window start/stop in seconds relative to the cue; default
        :data:`cfg.TRIAL_START_OFFSET_SEC` (-0.5) / :data:`cfg.TRIAL_STOP_OFFSET_SEC` (4.0).
    standardize : bool
        Apply the per-channel z-score. Default True.

    Returns
    -------
    dict
        ``{"train": (X, y), "eval": (X, y)}`` with ``X`` shaped
        ``(n_trials, 22, 1125)`` float32 and ``y`` int64 in ``cfg.CLASS_NAMES`` order.
    """
    import numpy as np
    from braindecode.datasets import MOABBDataset
    from braindecode.preprocessing import (
        Preprocessor,
        create_windows_from_events,
        preprocess,
    )

    tmin = cfg.TRIAL_START_OFFSET_SEC if tmin is None else tmin
    tmax = cfg.TRIAL_STOP_OFFSET_SEC if tmax is None else tmax

    dataset = MOABBDataset(dataset_name=cfg.DATASET_NAME, subject_ids=[subject])

    # Keep only the 22 EEG channels (drop the 3 EOG + stim channels); no filter.
    preprocess(dataset, [Preprocessor("pick_types", eeg=True, eog=False, stim=False)])

    sfreq = dataset.datasets[0].raw.info["sfreq"]
    # Window = [cue + tmin, cue + tmax]. Each trial is annotated with a 4 s
    # duration, so the stop offset is measured from the trial end (cue + 4 s):
    # start = round(-0.5 * 250) = -125, stop = 0  ->  length 1125 samples.
    start_offset = int(round(tmin * sfreq))
    stop_offset = int(round((tmax - cfg.TRIAL_STOP_OFFSET_SEC) * sfreq))
    windows = create_windows_from_events(
        dataset,
        trial_start_offset_samples=start_offset,
        trial_stop_offset_samples=stop_offset,
        preload=True,
    )

    sessions = {}
    for sess, ws in windows.split("session").items():
        X = np.stack([x for x, _, _ in ws]).astype("float32")   # (n_trials, 22, 1125)
        y = np.asarray([yy for _, yy, _ in ws], dtype="int64")
        sessions[SESSION_LABELS.get(sess, sess)] = (X, y)

    if standardize and "train" in sessions and "eval" in sessions:
        Xtr, ytr = sessions["train"]
        Xte, yte = sessions["eval"]
        Xtr, Xte = _standardize_train_test(Xtr, Xte)
        sessions["train"] = (Xtr.astype("float32"), ytr)
        sessions["eval"] = (Xte.astype("float32"), yte)

    return sessions
