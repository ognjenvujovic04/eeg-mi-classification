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
