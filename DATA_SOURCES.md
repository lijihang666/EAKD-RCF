# Data Sources, Provenance, Preprocessing, and Licensing (All 11 Benchmarks)

Raw third-party datasets are **not** redistributed in this repository to respect third-party licensing and historical redistribution boundaries. All 11 experimental benchmarks (9 core + 2 external) are publicly accessible from their official archives and verified against SHA-256 checksums via `python src/download_datasets.py`.

## 1. Complete Dataset Provenance & Integrity Summary

| Dataset | Role | n | Features | Pos (n1) | IR (n0/n1) | Missing Cells | Dup-Feature Rows (Max Group) | Raw File SHA-256 | Declared License |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `BCWO` | Core (9-DS) | 699 | 9 | 241 | 1.90 | 16 | 236 (27) | `402c585309c39923...` | CC BY 4.0 (UCI page) |
| `Haberman` | Core (9-DS) | 306 | 3 | 81 | 2.78 | 0 | 23 (3) | `b4b7a32586a5668f...` | CC BY 4.0 (UCI page) |
| `Heart` | Core (9-DS) | 303 | 13 | 139 | 1.18 | 6 | 0 (1) | `a74b7efa387bc9d1...` | CC BY 4.0 (UCI page) |
| `Hepatitis` | Core (9-DS) | 155 | 19 | 32 | 3.84 | 167 | 0 (1) | `9971f9d18abb4fc9...` | CC BY 4.0 (UCI page) |
| `Mammographic` | Core (9-DS) | 961 | 5 | 445 | 1.16 | 162 | 319 (9) | `072051c896fb14f8...` | CC BY 4.0 (UCI page) |
| `Pima` | Core (9-DS) | 768 | 8 | 268 | 1.87 | 652 | 0 (1) | `6bfe5d0f379d17a0...` | UNCLEAR / WITHDRAWN_FROM_UCI (historical research benchmark; no explicit redistribution license) |
| `Sick` | Core (9-DS) | 2,800 | 29 | 171 | 15.37 | 4556 | 47 (6) | `81d4e8ae85233d45...` | CC BY 4.0 (UCI page) |
| `WDBC` | Core (9-DS) | 569 | 30 | 212 | 1.68 | 0 | 0 (1) | `d606af411f3e5be8...` | CC BY 4.0 (UCI page) |
| `WPBC` | Core (9-DS) | 198 | 33 | 47 | 3.21 | 4 | 0 (1) | `f2bd5ccdb6086fa8...` | CC BY 4.0 (UCI page) |
| `Mammography_OpenML` | External (2-DS) | 11,183 | 6 | 260 | 42.01 | 0 | 3,335 (3,329) | `495e3e9689e740a0...` | OpenML declared 'Public' (no explicit SPDX license) |
| `Abalone19_KEEL` | External (2-DS) | 4,174 | 8 | 32 | 129.44 | 0 | 0 (1) | `6aa5b1ffd05eb4c8...` | KEEL research benchmark (citation requested); underlying UCI Abalone is CC BY 4.0 |
| `UCI_Abalone_Original_4177` | External Base (Attribution Source) | 4,177 | 8 | 32 | 129.53 | 0 | 0 (1) | `de37cdcdcaaa50c3...` | Creative Commons Attribution 4.0 International (CC BY 4.0) |

Full unclipped SHA-256 hashes for the 9 core inputs are frozen in `configs/input_hashes.csv`.

## 2. Special Provenance, Conversion, and Boundary Notes

### 2.1 Pima Indians Diabetes (`pima.csv`)
- **Origin**: National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK; Smith et al., 1988, *Proc. Annu. Symp. Comput. Appl. Med. Care*, pp. 261–265), historically distributed through the UCI Machine Learning Repository and subsequently withdrawn by UCI due to redistribution/permission constraints; standard mirrors remain hosted on OpenML (`https://www.openml.org/d/37`, `diabetes`).
- **Schema & Mapping**: 768 samples, 8 numeric attributes, binary target (`1` = diabetes positive, 268; `0` = negative, 500; IR = 1.87). Zero raw `NaN` missing tokens; biological zero readings are left unaltered and standardized strictly inside $D_{\text{sub}}$.
- **Redistribution Policy**: Because no explicit open redistribution license exists, `pima.csv` is **never bundled** in this repository. Users obtain the file independently and verify exact integrity against SHA-256 `6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af` via `python src/download_datasets.py --verify-core --data-dir <path>`.

### 2.2 Mammography_OpenML (OpenML ID 310) — Distinct from Core `Mammographic`
- **Official Source**: `https://www.openml.org/d/310` (Metadata API: `https://www.openml.org/api/v1/json/data/310`; Version 1, file ID `52214`, `mammography.arff`; Raw ARFF SHA-256 `495e3e9689e740a0de044feb2ebd3ecd2d30c13d725e3d820ea2afd7454c3f3b`, OpenML MD5 `5feded5bcc067a737ec94f50ad42e93a`).
- **Distinction**: Completely distinct from UCI *Mammographic Mass* (`Mammographic`, $n = 961$, 5 features, IR = 1.16) used in the 9-dataset core benchmark.
- **Identical-Feature Group Structure & Clinical Boundary**: Across 11,183 rows (6 features, 260 positives, IR = 42.01, 0 missing cells), there are 7,848 unique feature vectors and 3,335 duplicate-feature rows dominated by one 3,329-row conflicting-label group (3,322 negative, 7 positive). Our pre-locked external protocol **M-A** (`configs/M_PROTOCOL_LOCK.json`, `configs/mammography_locked_splits.json`) keeps all identical-feature groups 100% intact across train/validation/test and inner OOF splits. Because OpenML ID 310 contains **no patient identifiers**, group-aware splitting prevents identical-feature leakage only and **does not** constitute patient-level independent clinical validation.
- **License & Acquisition**: OpenML declares `Public` without an explicit SPDX identifier; raw data is not bundled. Download directly via `python src/download_datasets.py --download-external` (uses `sklearn.datasets.fetch_openml(data_id=310, as_frame=True)`).

### 2.3 Abalone19_KEEL (`cod=115`) & Exact Derivation from UCI Abalone (CC BY 4.0)
- **KEEL Source**: `https://sci2s.ugr.es/keel/dataset.php?cod=115` (`abalone19.dat`, SHA-256 `6aa5b1ffd05eb4c8c74bb07e6bab248cdb4fc327f5f62bb77339097e92bc76fa`; 4,174 rows, 8 features [`Sex` categorical + 7 continuous], 32 positives [`Rings == 19`], 4,142 negatives, IR = 129.44, 0 missing cells, 0 duplicates).
- **UCI Base Source**: UCI Abalone ID 1 (`https://archive.ics.uci.edu/dataset/1/abalone`, DOI `10.24432/C55C7W`, **CC BY 4.0**, Nash et al., 1994; 4,177 rows, `abalone.data` SHA-256 `de37cdcdcaaa50c309d514f248f7c2302a5f1f88c168905eba23fe2fbc78449f`, 0 exact or feature duplicates).
- **Exact Verified Conversion**: Forensic subsequence auditing confirms KEEL `abalone19.dat` drops exactly three non-duplicate negative rows at **0-based UCI indices `[716, 805, 4176]`** (generic deduplication does **not** reproduce KEEL `abalone19`). Running `python src/external/convert_uci_abalone_to_keel19.py` (invoked automatically by `src/download_datasets.py --download-external`) legally reconstructs the exact 4,174-row `Abalone19_KEEL` dataset from CC BY 4.0 UCI Abalone with 0 discrepancies.

## 3. Leakage-Free Preprocessing Rule (All 11 Datasets)
For every outer fold and nested inner OOF fold, median/mode imputation, categorical one-hot encoding (`Sex` in Abalone19, categorical thyroid indicators in Sick), and `StandardScaler` are fitted **strictly on the training subset ($D_{\text{sub}}$ or $D_{\text{sub}} \setminus D_k$)** and applied transform-only to $D_{\text{val}}$ and $D_{\text{test}}$.
