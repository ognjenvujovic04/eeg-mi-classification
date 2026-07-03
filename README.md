# EEG Motor Imagery Classification — BCI Competition IV dataset 2a

Classify which imagined movement occurred from raw EEG, on the **BCI Competition IV dataset 2a**
benchmark — 9 subjects, **4 classes** (left hand / right hand / feet / tongue), **22 EEG channels**
@ **250 Hz**, ~288 trials/session, two sessions per subject (train `T` / eval `E`). Data is loaded
and formatted automatically via **braindecode + MOABB** (dataset `BNCI2014_001`).

The approach goes classical → deep → attention: **FBCSP+SVM** (CSP+LDA fallback) →
**EEGNet** → **ATCNet**, evaluated both **within-subject** and **cross-subject (LOSO)**. Metrics:
accuracy, macro F1, weighted F1, confusion matrices.

## Repository layout

```
eeg_mi/            # all reusable logic (importable package)
  config.py        # sfreq, bands, class names, seeds, window params, paths
  data.py          # load + preprocess 2a via braindecode/MOABB; split train/eval sessions
  classical.py     # FBCSP+SVM (CSP+LDA fallback)
  models.py        # thin builders for EEGNetv4, ATCNet
  train.py         # EEGClassifier (skorch) config + fit
  evaluate.py      # macro/weighted F1, confusion matrix, plots, save results JSON
  experiments.py   # within_subject() and loso() runners over 9 subjects
notebooks/         # 01_data / 02_classical / 03_deep_eval / 04_results
results/           # metrics_*.json + figures/*.png (committed)
requirements.txt
presentation.pdf   # slides for the defense
```

Notebooks stay thin — a short markdown note before each code cell, code that imports from
`eeg_mi/`, a plot, and a one-line conclusion. Every notebook must survive **"Restart & Run All"**.

## Setup (local, RTX GPU)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 1) Install PyTorch with CUDA wheels first (adjust cuXXX to your CUDA version):
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2) Install the rest:
pip install -r requirements.txt
```

Verify the GPU is visible:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

> **First run downloads the dataset.** The first time the data is loaded, MOABB/MNE downloads BCI
> IV 2a (~hundreds of MB) and caches it to the MNE data directory (`~/mne_data` by default). This
> needs an internet connection once; subsequent runs use the cache.

The notebooks are kept Kaggle-compatible (free T4/P100) as a fallback compute target — each has a
commented `# !pip install ...` cell for that environment.

## Running

Open the notebooks in order and use "Restart & Run All":

- `notebooks/01_data.ipynb` — load, inspect, and sanity-check the dataset.
- `notebooks/02_classical.ipynb` — classical CSP/FBCSP baseline.
- `notebooks/03_deep_eval.ipynb` — EEGNet / ATCNet.
- `notebooks/04_results.ipynb` — aggregate metrics and figures.

Metrics are saved to `results/metrics_*.json` and figures to `results/figures/`, so notebooks
load-and-plot instead of recomputing.

## Dataset & references

- BCI Competition IV dataset 2a — https://www.bbci.de/competition/iv/
- EEGNet — Lawhern et al. (2018), https://arxiv.org/abs/1611.08024
- ATCNet — Altaheri et al. (2023), IEEE TII, https://ieeexplore.ieee.org/document/9852687

See `Ognjen Vujovic prijedlog projekta.pdf` for the full project specification.
