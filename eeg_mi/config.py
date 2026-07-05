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
PREDS_DIR = RESULTS_DIR / "preds"          # per-run predictions (git-ignored)
HISTORY_DIR = RESULTS_DIR / "history"      # per-epoch training histories (git-ignored)

for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, PREDS_DIR, HISTORY_DIR):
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
# Preprocessing / epoching
# --------------------------------------------------------------------------- #
# Broadband filter for the *classical* CSP fallback. The deep pipeline
# (load_subject_windows) deliberately does NOT band-pass — it feeds the raw
# broadband signal and lets the network learn its own filters.
BANDPASS = (4.0, 40.0)                     # (l_freq, h_freq) [Hz]

# Filter bank for FBCSP (classical baseline): 4 Hz-wide bands over 4-40 Hz.
FILTER_BANK = [(low, low + 4.0) for low in range(4, 40, 4)]

# Exponential-moving-standardization factor (braindecode default style).
# Kept for the data-exploration notebook; the deep pipeline uses per-channel
# z-score standardisation instead.
EMS_FACTOR_NEW = 1e-3
EMS_INIT_BLOCK_SIZE = 1000

# Motor-imagery window for the DEEP pipeline (braindecode create_windows_from_events).
# With MOABB's cue-aligned events (cue at 2.0 s) this is [cue - 0.5 s, cue + 4.0 s]
# -> 1125 samples (4.5 s) at 250 Hz. NOTE: braindecode measures the start offset from
# the annotated trial onset, so the -0.5 here is the standard 2a recipe.
TRIAL_START_OFFSET_SEC = -0.5
TRIAL_STOP_OFFSET_SEC = 4.0

# Motor-imagery window for the CLASSICAL FBCSP pipeline (mne.Epochs tmin/tmax,
# measured directly from the cue event). This is a clean post-cue MI window
# [cue + 0.5 s, cue + 4.0 s]; unlike the deep offsets above it must NOT dip
# before the cue, or the pre-cue baseline dilutes the CSP band-power features.
CLASSICAL_TRIAL_START_SEC = 0.5
CLASSICAL_TRIAL_STOP_SEC = 4.0

# --------------------------------------------------------------------------- #
# Deep-learning training defaults (EEGNet / ATCNet via braindecode EEGClassifier)
# --------------------------------------------------------------------------- #
DEEP_MAX_EPOCHS = 500
DEEP_PATIENCE = 100         # EarlyStopping patience (epochs w/o valid-ACC gain)
DEEP_N_RUNS = 1             # independent runs per subject; keep the best
DEEP_BATCH_SIZE = 64
DEEP_LR = 1e-3
DEEP_WEIGHT_DECAY = 0.0

# ReduceLROnPlateau schedule: decay the LR by DEEP_LR_FACTOR after
# DEEP_LR_PATIENCE epochs without a valid-LOSS gain, down to DEEP_LR_MIN.
DEEP_LR_FACTOR = 0.9
DEEP_LR_PATIENCE = 20
DEEP_LR_MIN = 1e-4

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42
