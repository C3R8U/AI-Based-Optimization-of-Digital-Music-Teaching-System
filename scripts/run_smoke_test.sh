#!/usr/bin/env bash
set -euo pipefail

python scripts/generate_synthetic_data.py --out_dir data/synthetic --n_train 64 --n_val 16 --n_test 16
python scripts/preprocess_synthetic.py --data_dir data/synthetic --out_dir features/synthetic --manifests_dir manifests
python scripts/train.py --config configs/paper_default.yaml
python scripts/evaluate.py --config configs/paper_default.yaml --checkpoint outputs/run_001/best.keras
