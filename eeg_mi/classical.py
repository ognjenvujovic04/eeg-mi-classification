"""Classical motor-imagery baseline for BCI IV 2a.

**FBCSP + SVM**, built entirely on ``mne.decoding.CSP`` and ``scikit-learn`` (no
re-implemented models). It is the main classical baseline and the method that
won the original BCI Competition IV 2a: a **filter bank** (nine 4 Hz bands over
4-40 Hz) with an independent CSP per band; the per-band log-variance features are
concatenated and fed to an RBF-kernel SVM whose ``C`` / ``gamma`` are chosen by
cross-validation on the training session only.

CSP is fit on the **training session only** and merely *applied* to the eval
session, so no information crosses the train/eval boundary (see the data-leakage
checklist in ``claude_context/eeg-ml-notes.md``).
"""

from __future__ import annotations

import numpy as np
from mne.decoding import CSP
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import eeg_mi.config as cfg


def _make_csp(n_components):
    """A multiclass CSP producing log-variance features.

    ``reg="ledoit_wolf"`` shrinks the covariance estimates, which matters with
    2a's small per-class training sets; ``log=True`` returns the log-variance of
    each spatially filtered component (approximately Gaussian, so it suits LDA).
    """
    return CSP(n_components=n_components, reg="ledoit_wolf", log=True,
               norm_trace=False)


class FBCSP:
    """Filter-bank CSP feature extractor.

    Fits one :func:`_make_csp` per frequency band and concatenates the per-band
    log-variance features into a single feature vector per trial. Input arrays
    are shaped ``(n_bands, n_trials, n_channels, n_times)`` as produced by
    :func:`eeg_mi.data.load_subject_filterbank`.
    """

    def __init__(self, n_components=4):
        self.n_components = n_components
        self.csps_ = None

    def fit(self, X_bands, y):
        self.csps_ = []
        for Xb in X_bands:
            self.csps_.append(_make_csp(self.n_components).fit(Xb, y))
        return self

    def transform(self, X_bands):
        feats = [csp.transform(Xb) for csp, Xb in zip(self.csps_, X_bands)]
        return np.concatenate(feats, axis=1)

    def fit_transform(self, X_bands, y):
        return self.fit(X_bands, y).transform(X_bands)


def run_fbcsp_svm(train, test, n_components=4, cv=5):
    """Fit FBCSP+SVM on ``train`` and predict ``test``.

    ``train`` / ``test`` are ``(X_bands, y)`` tuples from
    :func:`eeg_mi.data.load_subject_filterbank`. The CSP filter bank is fit on
    the training session; the SVM's ``C`` / ``gamma`` are selected by ``cv``-fold
    cross-validation on the training features only. Returns
    ``(y_pred, (fbcsp, fitted_svm))``.
    """
    X_tr_bands, y_tr = train
    X_te_bands, _ = test

    fbcsp = FBCSP(n_components).fit(X_tr_bands, y_tr)
    F_tr = fbcsp.transform(X_tr_bands)
    F_te = fbcsp.transform(X_te_bands)

    svm = GridSearchCV(
        make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=cfg.SEED)),
        {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01, 0.1]},
        cv=cv,
        n_jobs=-1,
    )
    svm.fit(F_tr, y_tr)
    return svm.predict(F_te), (fbcsp, svm)
