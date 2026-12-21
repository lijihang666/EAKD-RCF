# 02_DATASET_PROVENANCE — External Datasets Provenance, Licensing, and Verification

Generated: 2026-12-21 (R1.5.4.1 P0 Authoritative Verification)

## 1. Mammography_OpenML (OpenML Dataset ID 310)
- **Official Page**: https://www.openml.org/d/310
- **Official Metadata API**: https://www.openml.org/api/v1/json/data/310
- **Official Raw File URL**: https://openml.org/data/v1/download/52214/mammography.arff (Version 1, file_id 52214)
- **Raw ARFF SHA256**: `495e3e9689e740a0de044feb2ebd3ecd2d30c13d725e3d820ea2afd7454c3f3b` (matches official OpenML MD5 `5feded5bcc067a737ec94f50ad42e93a` and historical local cache byte-for-byte).
- **Cross-check via `sklearn.datasets.fetch_openml(data_id=310, as_frame=True)`**: `EXACT_MATCH=True` across all 11,183 rows, 6 continuous features, and binary target.
- **Label Semantics & Mapping**: Original ARFF class `1` (microcalcification / positive) -> `target = 1` (260 rows); `-1` (negative) -> `target = 0` (10,923 rows). Imbalance ratio `IR = 42.011538`. Missing cells: `0`.
- **Distinction from Core Benchmark**: Completely distinct from the UCI *Mammographic Masses* dataset (`961` rows, `5` features, `IR = 1.16`) used in the 9-dataset core benchmark.
- **Duplicate & Group Structure**:
  - `7,848` unique identical-feature groups across `11,183` rows (`3,335` duplicate-feature rows).
  - `3` non-singleton groups: Group `g=0` has `3,329` rows (`3,322` negative, `7` positive — the **sole conflicting-label group**), Group `g=7` has `5` rows (`0` positive), Group `g=1` has `4` rows (`0` positive); the remaining `7,845` groups are singletons.
  - All identical-feature groups (including the 3,329-row conflicting-label group) are kept intact across all train/val/test and nested OOF/calibration splits. Because OpenML 310 provides no patient identifier, group-aware splitting prevents identical-feature leakage only and **does not** constitute patient-level independent validation.
- **License & Redistribution Boundary**: OpenML metadata declares `licence: "Public"` without an explicit standard SPDX license (e.g., CC BY / CC0). Therefore, raw data is **retained locally only and NOT redistributed** in public GitHub/release packages; we publish the exact download/verification script, official OpenML ID/URL, and SHA256/MD5 checksums.

## 2. Abalone19_KEEL (KEEL cod=115) and UCI Original Abalone (ID 1, CC BY 4.0)
- **KEEL Official Page**: https://sci2s.ugr.es/keel/dataset.php?cod=115
- **KEEL Official Complete Archive**: `https://sci2s.ugr.es/keel/dataset/data/imbalanced/abalone19.zip` -> `abalone19.dat`
  - **Raw DAT SHA256**: `6aa5b1ffd05eb4c8c74bb07e6bab248cdb4fc327f5f62bb77339097e92bc76fa` (byte-for-byte identical to historical local cache `E:\FESS-KD\FESS-KD\data\_sources\Abalone19_KEEL115\abalone19.dat`).
  - **Official 5-Fold Reference Archive**: `https://sci2s.ugr.es/keel/dataset/data/imbalanced/abalone19-5-fold.zip` (10 files downloaded for reference).
  - **Profile**: `4,174` rows, `8` features (`Sex` categorical `{M, F, I}` + `7` numeric measurements), `32` positive (`positive` -> `target = 1`, original `Rings == 19`), `4,142` negative (`negative` -> `target = 0`), `IR = 129.4375`, `0` missing cells, `0` duplicate-feature rows (`4,174` unique singleton feature rows).
- **UCI Original Abalone**:
  - **Official Page**: https://archive.ics.uci.edu/dataset/1/abalone
  - **DOI**: `10.24432/C55C7W`
  - **Official Archive**: `https://archive.ics.uci.edu/static/public/1/abalone.zip` -> `abalone.data`
  - **Raw `abalone.data` SHA256**: `de37cdcdcaaa50c309d514f248f7c2302a5f1f88c168905eba23fe2fbc78449f`
  - **Verified License**: **Creative Commons Attribution 4.0 International (CC BY 4.0)** (confirmed on official UCI dataset page).
  - **Profile**: `4,177` rows, `8` features + `Rings` (target `Rings == 19` gives `32` positives, `4,145` negatives), `0` exact row duplicates, `0` feature-only duplicates.
- **Exact Derivation Audit (UCI 4,177 -> KEEL 4,174)**:
  - Exact multiset and ordered-subsequence verification proves `abalone19.dat` (`4,174` rows) is an **exact ordered subsequence** of UCI `abalone.data` (`4,177` rows) with `0` extra rows and exactly `3` negative rows removed at **0-based UCI indices `[716, 805, 4176]`**:
    1. UCI index `716`: `Sex=I, Length=0.29, Diameter=0.205, Height=0.07, Whole_weight=0.0975, Shucked_weight=0.036, Viscera_weight=0.019, Shell_weight=0.035, Rings=8` (`target=0`)
    2. UCI index `805`: `Sex=M, Length=0.405, Diameter=0.305, Height=0.12, Whole_weight=0.3185, Shucked_weight=0.1235, Viscera_weight=0.0905, Shell_weight=0.095, Rings=7` (`target=0`)
    3. UCI index `4176` (final row of UCI): `Sex=M, Length=0.71, Diameter=0.555, Height=0.195, Whole_weight=1.9485, Shucked_weight=0.9455, Viscera_weight=0.3765, Shell_weight=0.495, Rings=12` (`target=0`)
  - **Important finding**: UCI `abalone.data` contains **0 exact duplicates and 0 feature-only duplicates**. Those 3 removed rows are NOT duplicate rows; generic deduplication does NOT reproduce KEEL `abalone19`.
  - **Reproducible Legal Reconstruction**: Using `src/convert_uci_abalone_to_keel19.py` on official CC BY 4.0 UCI `abalone.data` reproduces KEEL `abalone19_keel_115.csv` with **0 difference** across all 4,174 rows, 8 features, and 32 positives (`EXACT_EQUIVALENCE_VERIFIED`).
  - **Attribution & Redistribution Policy**: Under UCI's CC BY 4.0 license (Nash et al., 1994, DOI `10.24432/C55C7W`) and KEEL's benchmark citation convention (Alcala-Fdez et al., 2011), we retain raw files locally, do NOT upload KEEL's raw archive to GitHub, and publish the reproducible UCI->KEEL conversion script with full attribution and checksum verification.

## 3. Core 9-Dataset Frozen Hash & Environment Pre-Check
- Python `3.8.15` (`E:\Anaconda\envs\GPU_118\python.exe`), `numpy 1.24.4`, `scipy 1.10.1`, `pandas 2.0.3`, `scikit-learn 1.3.2`, `torch 2.1.0+cu118`, `imbalanced-learn 0.12.4`, `xgboost 2.1.4`.
- All `9/9` frozen core dataset input SHA256 hashes verified intact against `R145_resume_E/configs/input_hashes.csv`.
- Historical `R145_resume_E/external/Abalone19_KEEL`: `25` fold directories, `700` `.done` checkpoints (`25 × 28`), `0` `.error` files.
