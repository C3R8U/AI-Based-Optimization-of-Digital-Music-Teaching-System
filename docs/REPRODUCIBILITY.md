# Reproducibility Notes

## Version locking
- Pin exact dependency versions via `pip freeze > requirements_lock.txt` after installation if you need strict bitwise reproducibility.

## Determinism
This code sets seeds for:
- Python random
- NumPy
- TensorFlow

On GPU, some operations can remain non-deterministic depending on drivers and kernels.

## Output artifacts
- `outputs/<run_id>/` stores logs, checkpoints, metrics, and the exact config used.
- `splits/` stores CSV files listing sample IDs for train/val/test.

## What is not redistributed
Due to licensing and privacy constraints, raw audio and any real-user recordings are not included in this repository.
Use the provided scripts to download public datasets from their official sources.
