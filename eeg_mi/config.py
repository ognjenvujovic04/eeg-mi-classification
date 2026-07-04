"""Central configuration for the BCI IV 2a motor-imagery project.

All tunable constants (paths, dataset facts, filter bands, epoching window,
random seed) live here so notebooks and package modules share one source of
truth. Importing this module also redirects the MOABB/MNE dataset download into
a repo-local ``data/`` folder (git-ignored) instead of the global ``~/mne_data``.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"          # dataset cache (git-ignored)
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Redirect MOABB/MNE downloads into DATA_DIR. MNE resolves the dataset path from
# env vars first, so this keeps the ~500 MB BCI IV 2a cache inside the project
# without touching the user's global MNE config. ``setdefault`` respects an
# explicit override if the user already set these.
os.environ.setdefault("MNE_DATA", str(DATA_DIR))
os.environ.setdefault("MNE_DATASETS_BNCI_PATH", str(DATA_DIR))


def _install_moabb_windows_path_fix() -> None:
    """Work around a MOABB (>=1.5) bug that misplaces downloads on Windows.

    MOABB's ``download._sanitize_path`` strips characters illegal in filenames
    by replacing every ``:`` in the *entire* destination path with ``-``. On
    Windows this also clobbers the drive-letter colon (``C:\\...`` -> ``C-\\...``),
    turning the absolute cache path into a *relative* one. The ~500 MB dataset
    then lands under the notebook's working directory (e.g.
    ``notebooks/C-/Users/.../data``) instead of :data:`DATA_DIR`, leaving
    ``data/`` empty.

    We replace the helper with one that sanitizes only the part *after* the
    drive anchor, so ``C:\\`` stays intact. On POSIX the anchor is ``/`` and the
    behaviour is unchanged, so this is safe on Kaggle/Colab too.
    """
    try:
        from moabb.datasets import download as _dl
    except Exception:
        return  # moabb not importable yet; loader will fail loudly on its own

    _illegal = ':*?"<>|'

    def _sanitize_path(path):
        path = Path(path)
        anchor = path.anchor  # "C:\\" on Windows, "/" on POSIX, "" if relative
        rest = str(path)[len(anchor):].translate({ord(c): "-" for c in _illegal})
        return Path(anchor + rest)

    _dl._sanitize_path = _sanitize_path


_install_moabb_windows_path_fix()

# --------------------------------------------------------------------------- #
# Dataset facts (BCI Competition IV dataset 2a)
# --------------------------------------------------------------------------- #
# MOABB >= 1.0 spells the dataset "BNCI2014_001" (older MOABB used "BNCI2014001").
DATASET_NAME = "BNCI2014_001"
SFREQ = 250.0                              # sampling rate [Hz]
SUBJECTS = list(range(1, 10))              # 9 subjects
N_CLASSES = 4

# The four motor-imagery classes. Keys match MOABB's event annotations; the
# order here defines the label index (0..3) used everywhere downstream.
CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]

# 22 EEG channels are kept; the 3 EOG channels are dropped before modelling.
# MOABB names the EOG channels EOG1/EOG2/EOG3 and also carries one stim channel
# (STI). Preprocessing keeps only the channels typed "eeg" and drops the rest.
N_EEG_CHANNELS = 22
EOG_CHANNELS = ["EOG1", "EOG2", "EOG3"]
STIM_CHANNEL = "STI"

# --------------------------------------------------------------------------- #
# Preprocessing / epoching (used by later commits; kept here as the single home)
# --------------------------------------------------------------------------- #
# Broadband filter for the deep models.
BANDPASS = (4.0, 40.0)                     # (l_freq, h_freq) [Hz]

# Filter bank for FBCSP (classical baseline): 4 Hz-wide bands over 4-40 Hz.
FILTER_BANK = [(low, low + 4.0) for low in range(4, 40, 4)]

# Exponential-moving-standardization factor (braindecode default style).
EMS_FACTOR_NEW = 1e-3
EMS_INIT_BLOCK_SIZE = 1000

# Motor-imagery window relative to the cue, in seconds.
TRIAL_START_OFFSET_SEC = 0.5
TRIAL_STOP_OFFSET_SEC = 4.0

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42
