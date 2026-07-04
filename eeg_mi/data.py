"""Data loading for BCI IV 2a.

This module currently exposes the *raw* loader used by the data-exploration
notebook. Preprocessing (band-pass, standardization, windowing) and the
train/eval session split are added in later commits.

The raw loader goes straight through **MOABB** (``BNCI2014_001.get_data``),
which downloads and caches the recordings and hands back plain MNE ``Raw``
objects. The download location is redirected to the repo-local ``data/`` folder
by importing :mod:`eeg_mi.config`.

We deliberately do *not* go through braindecode here: importing braindecode
pulls in torch (and torchaudio), which the data-exploration notebook does not
need. Keeping exploration on the lightweight MOABB/MNE path means 01_data runs
top-to-bottom even before the deep-learning stack is installed. The later
windowing step (a separate commit) is where braindecode enters.
"""

from __future__ import annotations

import eeg_mi.config as cfg  # noqa: F401  (import triggers the data-dir redirect)
from eeg_mi.config import SUBJECTS


class _Recording:
    """One ``(subject, session, run)`` recording.

    Exposes the same two attributes the exploration notebook reads off a
    braindecode dataset element: an MNE ``Raw`` via ``.raw`` and a metadata
    ``pandas.Series`` via ``.description`` (keys ``subject`` / ``session`` /
    ``run``).
    """

    def __init__(self, raw, description):
        self.raw = raw
        self.description = description


class RawRecordings:
    """A thin concatenation of :class:`_Recording` objects.

    Mirrors the small slice of braindecode's ``BaseConcatDataset`` API that the
    exploration notebook uses, namely a ``.datasets`` list whose elements expose
    ``.raw`` and ``.description``. This lets the notebook stay unchanged whether
    the raw data arrives via MOABB (here) or braindecode (later steps).
    """

    def __init__(self, datasets):
        self.datasets = datasets

    def __len__(self):
        return len(self.datasets)


def ensure_dataset_downloaded(subject_ids=None, verbose=True):
    """Download the BCI IV 2a cache into ``data/`` if it is not already present.

    Idempotent: subjects whose ``.mat`` files are already cached are skipped, so
    the *first* run downloads the full ~500 MB dataset and every later run (and
    the defense's "Restart & Run All") finds it on disk and downloads nothing.

    Files land under :data:`eeg_mi.config.DATA_DIR` thanks to the env-var
    redirect and the MOABB Windows drive-letter fix installed in
    :mod:`eeg_mi.config`.

    Parameters
    ----------
    subject_ids : int | list[int] | None
        Subject(s) to ensure. ``None`` covers all 9 subjects.
    verbose : bool
        Print a one-line-per-subject cached / downloading progress report.

    Returns
    -------
    pathlib.Path
        :data:`eeg_mi.config.DATA_DIR`, now containing the requested subjects.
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
        A concatenation of per-(subject, session, run) recordings. Each element
        exposes an MNE ``Raw`` via ``.raw`` and metadata via ``.description``
        (``subject`` / ``session`` / ``run``). Reads straight from the cache in
        ``data/`` (run :func:`ensure_dataset_downloaded` first).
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
    """Return a tidy per-recording summary table of a raw ``MOABBDataset``.

    One row per (subject, session, run): channel count, sampling rate, duration
    and number of cue annotations. Handy for a quick structural sanity check in
    the notebook.
    """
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

    MOABB annotates each cue with its class *name* (``left_hand`` ... ``tongue``).
    ``mne.events_from_annotations`` assigns those names arbitrary integer codes;
    here we translate each trial's code back to the fixed 0..3 label order used
    everywhere downstream, so labels are consistent across subjects and bands.
    """
    import numpy as np

    code_to_name = {code: name for name, code in event_id.items()}
    return np.array(
        [cfg.CLASS_NAMES.index(str(code_to_name[c])) for c in events[:, -1]]
    )


def _session_raws(subject):
    """Load one subject and concatenate its runs into one ``Raw`` per session.

    Returns ``{"0train": Raw, "1test": Raw}``. Runs within a session are simply
    concatenated (they are consecutive recordings of the same session); the two
    sessions are kept apart so the train/eval split never mixes them.
    """
    import mne

    by_session = {}
    for rec in load_raw_dataset(subject_ids=subject).datasets:
        by_session.setdefault(str(rec.description["session"]), []).append(rec.raw)
    return {
        sess: mne.concatenate_raws([r.copy() for r in raws])
        for sess, raws in by_session.items()
    }


def load_subject_filterbank(subject, bands=None, tmin=None, tmax=None):
    """Filter-bank epochs for one subject — the input for FBCSP.

    For every band in :data:`cfg.FILTER_BANK` (nine 4 Hz-wide bands over
    4-40 Hz) the subject's data is band-passed and epoched, giving one stack of
    trials per band. The raws are concatenated once per session and re-filtered
    per band (the labels are identical across bands, so ``y`` is computed once).

    Returns
    -------
    dict
        ``{"train": (X_bands, y), "eval": (X_bands, y)}`` where ``X_bands`` is a
        ``(n_bands, n_trials, 22, n_times)`` array.
    """
    import mne
    import numpy as np

    bands = cfg.FILTER_BANK if bands is None else bands
    tmin = cfg.TRIAL_START_OFFSET_SEC if tmin is None else tmin
    tmax = cfg.TRIAL_STOP_OFFSET_SEC if tmax is None else tmax

    out = {}
    for sess, raw in _session_raws(subject).items():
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
