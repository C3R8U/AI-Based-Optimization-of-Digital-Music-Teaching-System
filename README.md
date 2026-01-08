# Intelligent Music Teaching with CNN–LSTM (Reproducibility Package)

This repository contains the custom code used in the manuscript *“Intelligent Music Teaching System Based on a CNN–LSTM Hybrid Model”*.
It includes preprocessing, training, evaluation, and minimal test assets that enable readers to reproduce the main experimental pipeline.

## What is included
- `src/` TensorFlow (Keras) implementation of the CNN–LSTM hybrid model and training utilities.
- `scripts/` end-to-end scripts for data download (where permitted), preprocessing, training, and evaluation.
- `configs/` YAML configuration files used to run experiments.
- `tests/` a small synthetic test dataset and smoke tests to verify the pipeline.
- `docs/` reproducibility notes and environment details.

## Requirements
- OS: Linux/macOS recommended (tested on Ubuntu 20.04)
- Python: 3.10+
- GPU is optional (CUDA-capable GPU recommended for full training)

### Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

## Data access (public datasets)
This repository **does not redistribute** MAESTRO, MedleyDB, or MIREX audio due to licensing and platform restrictions.
Instead, it provides scripts that download data from official sources and build local manifests.

### MAESTRO (MIDI and Audio Edited for Synchronous TRacks and Organization)
- Dataset: MAESTRO v3.0.0
- License: CC BY-NC-SA 4.0
- Official page: https://magenta.tensorflow.org/datasets/maestro
Download and prepare:
```bash
bash scripts/download_maestro_v3.sh /path/to/data
python scripts/prepare_maestro.py --data_root /path/to/data/maestro-v3.0.0
```

### MedleyDB 2.0 Audio
- DOI: 10.5281/zenodo.1715174
MedleyDB distribution may require agreeing to terms on Zenodo. See:
```bash
python scripts/prepare_medleydb.py --data_root /path/to/data/medleydb
```
The script expects you to place the downloaded archive under the data root.

### MIREX (Music Information Retrieval Evaluation eXchange)
MIREX provides public “query set” downloads for some tasks; hidden sets are not downloadable.
This code supports using the downloadable query set as an external test set.

## Preprocessing
Audio is converted to mono, resampled to 22,050 Hz, trimmed, loudness-normalized, then converted to log-mel features.
Default parameters:
- STFT window: 2048, hop: 512
- mel bins: 128

Run:
```bash
python scripts/preprocess_audio.py --manifest manifests/maestro_train.csv --out_dir features/maestro
```

## Training
A multi-task setup is provided (classification + regression), matching the paper’s use-case.
```bash
python scripts/train.py --config configs/paper_default.yaml
```

## Evaluation
```bash
python scripts/evaluate.py --config configs/paper_default.yaml --checkpoint outputs/run_001/best.ckpt
```

## Replication (one-command demo)
For a quick end-to-end check using the included synthetic mini dataset:
```bash
bash scripts/run_smoke_test.sh
```

## Reproducibility notes
- Random seeds are set and logged.
- Dataset splits are saved under `splits/`.
- The repo includes `CITATION.cff` and a release workflow template for DOI archiving via Zenodo.

## License
Code: MIT License (see `LICENSE`).

## How to cite
After you mint a DOI from Zenodo for a tagged release, add it to `CITATION.cff` and cite the archived release DOI.
