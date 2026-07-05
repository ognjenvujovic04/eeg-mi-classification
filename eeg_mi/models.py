"""Thin builders for the deep models — wrappers around ``braindecode.models``.

* **EEGNetv4** — compact deep baseline (depthwise/separable convolutions).
* **ATCNet** — featured attention model (convolution + temporal-attention).

Input shape is read from the data (``n_chans`` / ``n_times``) so notebooks never
hard-code dimensions. braindecode renamed constructor args across releases
(``in_chans`` -> ``n_chans`` etc.); we probe the signature and pass whichever
names the installed version accepts.
"""

from __future__ import annotations

import inspect

import eeg_mi.config as cfg


def _resolve(module, *candidates):
    """Return the first of ``candidates`` present in ``module`` (handles the
    ``EEGNetv4`` -> ``EEGNet`` rename across braindecode releases)."""
    for name in candidates:
        cls = getattr(module, name, None)
        if cls is not None:
            return cls
    raise ImportError(
        f"none of {candidates} found in braindecode.models "
        f"(have: {[n for n in dir(module) if n[:1].isupper()]})"
    )


def _construct(cls, *candidate_kwargs):
    """Instantiate ``cls`` with the first kwarg set whose keys its signature
    supports — absorbs braindecode's cross-version argument renames."""
    params = inspect.signature(cls).parameters
    for kwargs in candidate_kwargs:
        if all(k in params for k in kwargs):
            return cls(**{k: v for k, v in kwargs.items() if k in params})
    raise TypeError(
        f"no supported constructor signature for {cls.__name__}; "
        f"tried {[list(k) for k in candidate_kwargs]}, have {list(params)}"
    )


def build_deep_model(name, n_chans, n_times, n_outputs=None, sfreq=None):
    """Return an untrained braindecode model instance.

    Parameters
    ----------
    name : str
        ``"eegnet"`` (EEGNet / EEGNetv4) or ``"atcnet"`` (ATCNet); case-insensitive.
    n_chans : int
        Number of EEG channels (22 for 2a).
    n_times : int
        Samples per window (input length in time).
    n_outputs : int | None
        Number of classes; defaults to :data:`cfg.N_CLASSES` (4).
    sfreq : float | None
        Sampling rate; defaults to :data:`cfg.SFREQ` (250 Hz). Used by the
        ``input_window_seconds`` fallback for older ATCNet signatures.

    Returns
    -------
    torch.nn.Module
    """
    from braindecode import models as bd_models

    n_outputs = cfg.N_CLASSES if n_outputs is None else n_outputs
    sfreq = cfg.SFREQ if sfreq is None else sfreq
    key = name.lower().replace("-", "").replace("_", "")

    modern = {"n_chans": n_chans, "n_outputs": n_outputs, "n_times": n_times}
    by_seconds = {"n_chans": n_chans, "n_outputs": n_outputs,
                  "input_window_seconds": n_times / sfreq, "sfreq": sfreq}
    legacy = {"in_chans": n_chans, "n_classes": n_outputs,
              "input_window_samples": n_times}

    if key in ("eegnet", "eegnetv4"):
        cls = _resolve(bd_models, "EEGNetv4", "EEGNet")
        return _construct(cls, modern, legacy)
    if key == "atcnet":
        cls = _resolve(bd_models, "ATCNet")
        return _construct(cls, modern, by_seconds, {**legacy, **by_seconds})
    raise ValueError(f"unknown model {name!r}; expected 'eegnet' or 'atcnet'")
