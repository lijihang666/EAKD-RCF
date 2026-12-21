# EAKD-RCF Scientific Reports Revision — Portable Reproducibility Package (R1.5.4.1)

## Frozen Method
- **Final-A (EAKD-RCF)**: Entropy-driven adaptive temperature (`T = 1 + H^2`), global reliability scaling (`REL_GLOBAL`), M13 target-excluded nested teacher weights (LR/RF sigmoid Platt, XGBoost `RAW_BY_DESIGN`), M12-S protocol, fixed fusion `0.75*s + 0.25*t`, 10-dim RCF head (`alpha in [0.50, 0.95]`), Effective Number (`beta = 0.999`), Brier auxiliary weight `0.05`, MLP `64-32`.
- **Frozen Configuration Hash**: `6558b7e1e61fe9d8b484ea6aaadc4f035133e04f17fd0b3be5f9ee6cd9f4585a`.

## Exact Environment
- Python `3.8.15`, NumPy `1.24.4`, SciPy `1.10.1`, pandas `2.0.3`, scikit-learn `1.3.2`, PyTorch `2.1.0+cu118`, imbalanced-learn `0.12.4`, XGBoost `2.1.4`.
- See `requirements_lock.txt` for complete pinned packages.
- Run with single-thread deterministic CPU environment:
  `CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1`

## Verification Commands
1. Dry-run enumeration:
   `python -B run_clean_repro.py --data-dir <DATA_DIR> --out-json repro.json --dry-run`
2. Full from-scratch real training reproduction on 4 representative folds (WDBC, Hepatitis, Abalone19_KEEL, Mammography_OpenML M-A) + test-label perturbation & determinism verification:
   `python -B run_clean_repro.py --data-dir <DATA_DIR> --out-json repro.json`

## Data Acquisition & Licensing
- Raw datasets are NOT bundled in this public code archive to respect redistribution boundaries.
- **Mammography_OpenML**: Download from OpenML ID 310 (`https://www.openml.org/d/310`, ARFF SHA256 `495e3e9689e740a0de044feb2ebd3ecd2d30c13d725e3d820ea2afd7454c3f3b`).
- **Abalone19_KEEL**: Reconstruct deterministically from official **UCI Abalone (CC BY 4.0, DOI 10.24432/C55C7W)** using `external_src/convert_uci_abalone_to_keel19.py` (Nash et al. 1994; Alcala-Fdez et al. 2011).
